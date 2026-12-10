"""Accelerated 4-rank FSDP2 full fine-tuning for dual-camera π0.5.

Keeps 100% of active Vision, VLM, Action Expert, and projection parameters trainable
in FP32 master weights while eliminating host gradient parking, sharding SigLIP layers
in BF16, amortizing CPU EMA updates, and supporting micro-batch >= 1 without CPU Adam
offloading when VRAM permits.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
from datetime import timedelta
import json
import logging
import math
import os
from pathlib import Path
import random
import shutil
from time import monotonic
from typing import Any

import numpy as np
from safetensors.torch import load_file
import torch
from torch import distributed as dist, nn
from torch.nn import functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, Shard
from torch.utils._pytree import tree_map_only

from export_dualcam_sidecar import HEIGHT, WIDTH, file_sha, sidecar_manifest_filename
from track3_adapter import BASE as BASE_CAMERA_KEY, CAMERAS, Track3Adapter, make_config
from track3_data import (
    ALL_STAGES_FULL, FOCUS_WEIGHTS, ROOT, STATE_NOISE_STD, Track3Dataset, Window,
    make_balanced_schedule,
)
from plan_b_adapter import ACTION_PAD, BASE_SHA256, Batch
from plan_b_data import (
    ACTION_DIM, ARM_DIM, BASE_DIR, DATASET_ROOT, HORIZON, RANDOM_SEED, PlanBDataset, SampleRef,
    compute_train_quantile_stats,
)
from adam_moments import park as park_moments, restore as restore_moments
from formal_export import TIE, dcp_key, sha
from pi05_joint import bind_from_verified_safetensors, install_joint_boundaries
from strict_adapter import load_weights
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from train_plan_b import (
    BETAS, Flow, MIN_LR, WEIGHT_DECAY, _export_checkpoint, clip_sharded_gradients, flow_mean,
    lr_for_step,
)

LOGGER = logging.getLogger(__name__)
WORLD_SIZE = 4
INACTIVE_EXPERT_PARAMS = frozenset({"policy.model.paligemma_with_expert.gemma_expert.lm_head.weight"})


class Full80StageDataset(Track3Dataset):
    """Read any selected subset of stages using full8 disk-backed mmap base_rgb arrays."""

    def __init__(self, episodes: Sequence[str] | None = None, stages: Sequence[int] | None = None,
                 *, root: Path = DATASET_ROOT, state_noise_std: float = STATE_NOISE_STD,
                 prompts: Mapping[str, str] | None = None, seed: int = RANDOM_SEED,
                 sidecar_dir: Path | None = None) -> None:
        selected = tuple(sorted(ALL_STAGES_FULL if stages is None else set(stages)))
        chosen = tuple(episodes or ())
        if not chosen or not selected or not set(selected) <= set(ALL_STAGES_FULL):
            raise ValueError("Invalid episode or stage selection for Full80StageDataset")
        sidecar_root = ROOT / "data_full80" if sidecar_dir is None else sidecar_dir
        self.manifests: dict[str, dict[str, Any]] = {}
        self.manifest_sha256s: dict[str, str] = {}
        self.base_rgbs: dict[str, np.ndarray] = {}
        for name in chosen:
            mpath = sidecar_root / f"{name}_full8_manifest.json"
            expected_file = f"{name}_full8_base_rgb.npy"
            if not mpath.exists():
                raise ValueError(f"Missing full8 sidecar manifest for {name}: {mpath}")
            manifest = json.loads(mpath.read_text())
            path = sidecar_root / expected_file
            row_count = int(manifest["rows"])
            if (manifest["episode"] != name or manifest["camera"] is not None
                    or row_count <= 0 or manifest["row_start"] != 0
                    or manifest["row_stop_exclusive"] != row_count
                    or manifest["base_rgb_file"] != expected_file or not path.exists()):
                raise ValueError(f"Invalid full8 sidecar identity or missing file for {name}")
            self.manifests[name] = manifest
            self.manifest_sha256s[name] = file_sha(mpath)
            self.base_rgbs[name] = np.load(path, allow_pickle=False, mmap_mode="r")
        first = chosen[0]
        self.manifest = self.manifests[first]
        self.manifest_sha256 = self.manifest_sha256s[first]
        self.base_rgb = self.base_rgbs[first]
        PlanBDataset.__init__(
            self, chosen, selected, root=root, state_noise_std=state_noise_std,
            prompts=prompts, seed=seed, rgb_cache=ROOT / "tmp/wrist",
        )
        for name in chosen:
            ep = self._episodes[name]
            manifest = self.manifests[name]
            row_count = int(manifest["rows"])
            base = self.base_rgbs[name]
            if base.shape != (row_count, HEIGHT, WIDTH, 3) or base.dtype != np.uint8:
                raise ValueError(f"Invalid full8 sidecar shape/dtype for {name}: {base.shape}, {base.dtype}")
            if (len(ep.state) != row_count or not len(ep.rows) or ep.rows[-1] >= row_count
                    or not manifest["alignment"].get("time_exact")):
                raise ValueError(f"Full8 sidecar alignment mismatch for {name}")


def _load_stage_dataset(args: argparse.Namespace) -> Track3Dataset:
    """Use Full80StageDataset when stage-12 sidecars are absent in data/ but full8 sidecars exist."""
    prompts = _read_map(args.prompts)
    selected = tuple(sorted(set(args.stages)))
    sidecar_dir = getattr(args, "sidecar_dir", None)
    if not (set(selected) <= {1, 2}):
        return Track3Dataset(
            args.episodes, args.stages, root=args.dataset,
            state_noise_std=args.state_noise_std, prompts=prompts, seed=args.seed,
            sidecar_dir=sidecar_dir,
        )
    chosen = tuple(args.episodes or ())
    has_step12 = sidecar_dir is None and bool(chosen) and all((ROOT / "data" / sidecar_manifest_filename(n)).exists() for n in chosen)
    full8_root = (ROOT / "data_full80") if sidecar_dir is None else sidecar_dir
    has_full80 = bool(chosen) and all((full8_root / f"{n}_full8_manifest.json").exists() for n in chosen)
    if has_full80 and not has_step12:
        return Full80StageDataset(
            args.episodes, args.stages, root=args.dataset,
            state_noise_std=args.state_noise_std, prompts=prompts, seed=args.seed,
            sidecar_dir=sidecar_dir,
        )
    return Track3Dataset(
        args.episodes, args.stages, root=args.dataset,
        state_noise_std=args.state_noise_std, prompts=prompts, seed=args.seed,
        sidecar_dir=sidecar_dir,
    )


def _sample_trimmed_pool(
    refs: Sequence[SampleRef],
    size: int,
    seed: int,
    weights: Mapping[str, float],
    final_settle_cap: float = 0.02,
    max_oversample: float = 3.0,
) -> list[SampleRef]:
    pools: dict[str, list[SampleRef]] = {}
    for ref in refs:
        pools.setdefault(ref.phase, []).append(ref)
    final_pool = pools.pop("final_settle", [])
    phases = [name for name in sorted(pools) if weights.get(name, 1.0) > 0.0]
    if not phases:
        raise ValueError("Trimmed pool has no active non-settle phases left")
    rng = np.random.default_rng(seed)
    final_count = min(int(size * final_settle_cap), size - len(phases)) if final_pool else 0
    budget = size - final_count
    weight_array = np.array([weights.get(name, 1.0) for name in phases], dtype=float)
    priority_motion = frozenset({"transport", "place_approach", "place_lower", "pick_lift", "pick_descend", "release"})
    caps = (
        np.array([max(1, int(math.floor(max_oversample * len(pools[p])))) for p in phases], dtype=int)
        if math.isfinite(max_oversample) and max_oversample > 0.0
        else np.full(len(phases), budget, dtype=int)
    )

    def _split_amount(indices: list[int], amount: int) -> np.ndarray:
        sub = np.zeros(len(indices), dtype=int)
        if amount <= 0 or not indices:
            return sub
        w = weight_array[indices]
        shares = amount * w / w.sum()
        sub = np.floor(shares).astype(int)
        rem = amount - int(sub.sum())
        if rem > 0:
            sub[np.argsort(-(shares % 1), kind="stable")[:rem]] += 1
        return sub

    counts = np.zeros(len(phases), dtype=int)
    if budget >= len(phases):
        counts[:] = np.minimum(1, caps)
    remaining = budget - int(counts.sum())
    redistribute = False
    while remaining > 0:
        avail = [i for i in range(len(phases)) if counts[i] < caps[i]]
        if not avail:
            counts += _split_amount(list(range(len(phases))), remaining)
            break
        if redistribute:
            prio = [i for i in avail if phases[i] in priority_motion]
            targets = prio if prio else avail
        else:
            targets = avail
        inc = _split_amount(targets, remaining)
        applied = 0
        for pos, idx in enumerate(targets):
            take = min(int(inc[pos]), int(caps[idx] - counts[idx]))
            counts[idx] += take
            applied += take
        if applied == 0:
            idx = targets[0]
            counts[idx] += 1
            applied = 1
        remaining -= applied
        redistribute = True

    schedule: list[SampleRef] = []
    if final_count > 0:
        picks = rng.choice(len(final_pool), size=final_count, replace=final_count > len(final_pool))
        schedule.extend(final_pool[i] for i in picks)
    for phase, count in zip(phases, counts, strict=True):
        pool = pools[phase]
        cycles, rest = divmod(int(count), len(pool))
        for _ in range(cycles):
            schedule.extend(pool[i] for i in rng.permutation(len(pool)))
        if rest > 0:
            schedule.extend(pool[i] for i in rng.choice(len(pool), size=rest, replace=False))
    return schedule


def parse_pair_weights(raw: str | None) -> dict[int, float] | None:
    """Parse comma-separated positive weights for 1-indexed task pairs."""
    if raw is None or not raw.strip():
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--pair-weights requires at least one positive weight")
    weights: dict[int, float] = {}
    for idx, item in enumerate(parts, start=1):
        val = float(item)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Invalid --pair-weights entry '{item}'; expected finite > 0")
        weights[idx] = val
    return weights


def make_trimmed_schedule(
    dataset: Track3Dataset,
    size: int,
    *,
    seed: int = RANDOM_SEED,
    phase_weights: Mapping[str, float] | None = None,
    pair_weights: Mapping[int, float] | None = None,
    horizon_slots: int = 16,
    arm_deg_thresh: float = 0.15,
    hand_thresh: float = 0.008,
    final_settle_cap: float = 0.02,
) -> tuple[list[SampleRef], dict[str, tuple[int, int]]]:
    """Filter interior motionless frames while retaining active transitions and 2% final_settle."""
    merged = FOCUS_WEIGHTS | dict(phase_weights or {})
    kept_refs: list[SampleRef] = []
    phase_stats: dict[str, list[int]] = {}
    rad_thresh = math.radians(arm_deg_thresh)
    for ep_name in dataset.episodes:
        ep = dataset._episodes[ep_name]
        state = ep.state
        stop_arr = ep.stop
        phases = ep.phases
        steps = ep.steps
        for row in ep.rows:
            ph = str(phases[row])
            counts = phase_stats.setdefault(ph, [0, 0])
            counts[0] += 1
            if ph == "final_settle":
                keep = True
            else:
                # Keep HORIZON=50 only for transport/place_approach; place_lower and all other phases strictly match --commit 8.
                long_horizon_phase = ph in {"transport", "place_approach"}
                eff_horizon = max(horizon_slots, HORIZON) if long_horizon_phase else horizon_slots
                end = min(int(stop_arr[row]), row + eff_horizon + 1)
                if end <= row + 1:
                    keep = False
                else:
                    fut = state[row + 1:end]
                    d_arm = float(np.max(np.abs(fut[:, :ARM_DIM] - state[row, :ARM_DIM])))
                    d_hand = float(np.max(np.abs(fut[:, ARM_DIM:ARM_DIM + 3] - state[row, ARM_DIM:ARM_DIM + 3])))
                    eff_rad_thresh = math.radians(0.02) if long_horizon_phase else rad_thresh
                    keep = (d_arm >= eff_rad_thresh) or (d_hand >= hand_thresh)
            if keep:
                counts[1] += 1
                kept_refs.append(SampleRef(ep_name, int(row), int(steps[row]), ph))

    by_pair: dict[int, list[SampleRef]] = {}
    for ref in kept_refs:
        pair = (ref.source_step - 1) // 2 + 1
        by_pair.setdefault(pair, []).append(ref)
    pairs = sorted(by_pair)
    if len(pairs) <= 1 or size < 32 * len(pairs):
        schedule = _sample_trimmed_pool(kept_refs, size, seed, merged, final_settle_cap=final_settle_cap)
    else:
        weights = np.array([float(pair_weights.get(p, 1.0)) if pair_weights else 1.0 for p in pairs], dtype=float)
        if np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValueError("pair_weights values must be finite and > 0")
        shares = size * weights / weights.sum()
        targets = np.floor(shares).astype(int)
        rem = size - int(targets.sum())
        if rem > 0:
            targets[np.argsort(-(shares % 1), kind="stable")[:rem]] += 1
        schedule = []
        for pair, target in zip(pairs, targets, strict=True):
            schedule.extend(_sample_trimmed_pool(by_pair[pair], int(target), seed + pair, merged,
                                                 final_settle_cap=final_settle_cap))
    np.random.default_rng(seed).shuffle(schedule)
    summary = {ph: (vals[0], vals[1]) for ph, vals in sorted(phase_stats.items())}
    return schedule, summary


def install_base_cam_slot_dropout(policy: PI05Policy) -> None:
    """Enable slot-preserving `base_0_rgb` masking when `_drop_base_cam` is present in batch."""
    orig_preprocess = policy._preprocess_images

    def _preprocess_with_slot_dropout(batch: dict[str, Any]):
        drop_flag = batch.get("_drop_base_cam")
        images, img_masks = orig_preprocess(batch)
        if isinstance(drop_flag, torch.Tensor) and bool(drop_flag.any()):
            drop_mask = drop_flag.to(device=images[0].device, dtype=torch.bool)
            images[0] = torch.where(drop_mask[:, None, None, None], torch.full_like(images[0], -1.0), images[0])
            img_masks[0] = img_masks[0] & (~drop_mask)
        return images, img_masks

    policy._preprocess_images = _preprocess_with_slot_dropout  # type: ignore[method-assign]


def sample_base_cam_dropout_mask(
    batch_size: int,
    prob: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample independent per-example booleans for dropping `base_0_rgb`."""
    if batch_size < 1 or not math.isfinite(prob) or not 0.0 <= prob < 1.0:
        raise ValueError("Invalid batch_size or base_cam_dropout probability")
    if prob <= 0.0:
        return np.zeros((batch_size,), dtype=bool)
    return rng.random(batch_size) < prob


def augment_training_rgb(
    images: np.ndarray,
    rng: np.random.Generator,
    *,
    spatial_jitter: float = 0.0,
) -> np.ndarray:
    """Apply per-sample photometric/noise aug and optional bounded spatial jitter."""
    if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
        raise ValueError(f"Expected (B, H, W, 3) uint8 images, got {images.shape}, {images.dtype}")
    count = len(images)
    if not count:
        return images
    if spatial_jitter > 0.0:
        scales = rng.uniform(1.0 - spatial_jitter, 1.0 + spatial_jitter, size=count)
        tx = rng.uniform(-spatial_jitter, spatial_jitter, size=count) * 2.0
        ty = rng.uniform(-spatial_jitter, spatial_jitter, size=count) * 2.0
        theta = torch.zeros((count, 2, 3), dtype=torch.float32)
        theta[:, 0, 0] = torch.from_numpy((1.0 / scales).astype(np.float32))
        theta[:, 1, 1] = torch.from_numpy((1.0 / scales).astype(np.float32))
        theta[:, 0, 2] = torch.from_numpy(tx.astype(np.float32))
        theta[:, 1, 2] = torch.from_numpy(ty.astype(np.float32))
        tensor = torch.from_numpy(images.copy()).permute(0, 3, 1, 2).float()
        grid = F.affine_grid(theta, list(tensor.shape), align_corners=False)
        warped = F.grid_sample(tensor, grid, mode="bilinear", padding_mode="border", align_corners=False)
        arr = warped.numpy()  # (B, 3, H, W)
    else:
        arr = np.transpose(images, (0, 3, 1, 2)).astype(np.float32)
    contrast = rng.uniform(0.90, 1.10, size=(count, 1, 1, 1)).astype(np.float32)
    brightness = rng.uniform(-12.0, 12.0, size=(count, 1, 1, 1)).astype(np.float32)
    color_gain = rng.uniform(0.94, 1.06, size=(count, 3, 1, 1)).astype(np.float32)
    sigma = rng.uniform(0.0, 4.0, size=(count, 1, 1, 1)).astype(np.float32)
    mean = arr.mean(axis=(2, 3), keepdims=True)
    arr = ((arr - mean) * contrast + mean + brightness) * color_gain
    arr = arr + rng.normal(0.0, 1.0, size=arr.shape).astype(np.float32) * sigma
    out = np.clip(np.rint(arr), 0.0, 255.0).astype(np.uint8)
    return np.transpose(out, (0, 2, 3, 1)).copy()


def resolve_step_phase_prompt(
    prompts: Mapping[str, str] | None,
    source_step: int,
    phase: str,
    fallback: str,
) -> str:
    """Resolve fine-grained `(source_step, phase)` prompt with clean fallbacks.

    Args:
        prompts: Optional mapping of composite or stage prompt keys to instructions.
        source_step: 1-based eight-step stage index.
        phase: Semantic sub-phase identifier.
        fallback: Inherited dataset window instruction when no override matches.

    Returns:
        Matched instruction string.
    """
    if not prompts:
        return fallback
    composite = f"step_{source_step}_{phase}"
    if composite in prompts:
        return prompts[composite]
    if phase in prompts:
        return prompts[phase]
    step_key = f"step_{source_step}"
    if step_key in prompts:
        return prompts[step_key]
    pair_key = f"pair_{(source_step - 1) // 2 + 1}"
    if pair_key in prompts:
        return prompts[pair_key]
    return prompts.get("default", fallback)


def prepare_training_batch(
    adapter: Track3Adapter,
    windows: Sequence[Window],
    device: str | torch.device = "cpu",
    *,
    prompts: Mapping[str, str] | None = None,
    zero_state_velocities: bool = False,
    hand_noise_std: float = 0.0,
    image_aug: bool = False,
    rng: np.random.Generator | None = None,
) -> Batch:
    """Stack a micro-batch of dual-camera windows and preprocess them via Track3Adapter.

    Args:
        adapter: Shared official quantile/image/tokenizer preprocessor.
        windows: Non-empty sequence of training windows matching one micro-batch.
        device: Destination device for the prepared model tensors.
        prompts: Optional mapping supporting `step_{s}_{phase}` or `pair_{p}` overrides.
        zero_state_velocities: Zero `state[:, 10:20]` to prevent velocity copying.
        hand_noise_std: Optional Gaussian std added to training hand positions `state[:, 6:9]`.
        image_aug: Apply lightweight per-sample visual augmentation to training RGB streams.
        rng: Optional per-rank NumPy RNG for hand state noise and visual augmentation.

    Returns:
        Model-ready batch dictionary on the requested device.
    """
    if not windows:
        raise ValueError("Expected at least one window to build a training micro-batch")
    generator = np.random.default_rng() if rng is None else rng
    wrist_rgb = np.stack([w.wrist_rgb for w in windows], axis=0)
    base_rgb = np.stack([w.base_rgb for w in windows], axis=0)
    if image_aug:
        wrist_rgb = augment_training_rgb(wrist_rgb, generator, spatial_jitter=0.0)
        base_rgb = augment_training_rgb(base_rgb, generator, spatial_jitter=0.0)
    state = np.stack([w.state.copy() for w in windows], axis=0)
    if hand_noise_std > 0:
        state[:, 6:9] = np.clip(
            state[:, 6:9] + generator.normal(0.0, hand_noise_std, size=(len(windows), 3)),
            0.0,
            1.0,
        ).astype(np.float32)
    if zero_state_velocities:
        state[:, 10:20] = 0.0
    action = np.stack([w.action for w in windows], axis=0)
    action_mask = np.stack([w.action_mask for w in windows], axis=0)
    tasks = [
        resolve_step_phase_prompt(prompts, w.ref.source_step, w.ref.phase, w.task)
        for w in windows
    ]
    return adapter.prepare_batch(
        wrist_rgb, state, tasks, base_rgb=base_rgb, action=action,
        action_mask=action_mask, device=device,
    )


def _cast_layer_inputs(_module: nn.Module, args: tuple[Any, ...],
                       kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Cast floating-point positional and keyword inputs to BF16 across forward and checkpoint replay."""
    cast = lambda t: t.to(torch.bfloat16) if t.is_floating_point() else t
    return tree_map_only(torch.Tensor, cast, args), tree_map_only(torch.Tensor, cast, kwargs)


def _local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


class TrainableShardEMA:
    """Maintain one CPU float32 EMA copy solely for trainable parameter shards owned by a rank."""

    def __init__(self, model: nn.Module, decay: float, *, every: int = 1) -> None:
        if not 0 <= decay < 1 or every < 1:
            raise ValueError("EMA decay must lie in [0,1) and every >= 1")
        self.base_decay = decay
        self.every = every
        self.effective_decay = decay ** every
        self.weights: dict[str, torch.Tensor] = {
            name: _local(param.detach()).to(device="cpu", dtype=torch.float32, copy=True)
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        if not self.weights:
            raise ValueError("TrainableShardEMA requires at least one trainable parameter")

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update local FP32 EMA shards with amortized effective decay."""
        alpha = 1.0 - self.effective_decay
        for name, param in model.named_parameters():
            if param.requires_grad:
                current = _local(param.detach()).to(device="cpu", dtype=torch.float32)
                self.weights[name].lerp_(current, alpha)


def _audit_full_optimizer(model: nn.Module, optim: torch.optim.Optimizer) -> tuple[int, int]:
    """Verify every parameter outside the unused dead expert lm_head is trainable and in optim."""
    named = dict(model.named_parameters())
    missing_inactive = sorted(INACTIVE_EXPERT_PARAMS - set(named))
    if missing_inactive:
        raise RuntimeError(f"Expected inactive parameter missing: {missing_inactive}")
    opt_ids = [id(p) for group in optim.param_groups for p in group["params"]]
    unique_ids = set(opt_ids)
    expected_ids = {id(p) for n, p in named.items() if n not in INACTIVE_EXPERT_PARAMS}
    if (len(opt_ids) != len(unique_ids) or opt_ids != [id(p) for n, p in named.items() if p.requires_grad]
            or unique_ids != expected_ids):
        raise RuntimeError("Optimizer must cover every trainable parameter uniquely")
    for name, param in named.items():
        if "lora_" in name:
            raise RuntimeError(f"Unexpected LoRA parameter in full fine-tune: {name}")
        if name in INACTIVE_EXPERT_PARAMS:
            if param.requires_grad:
                raise RuntimeError(f"Dead unused parameter must stay frozen: {name}")
        elif not param.requires_grad:
            raise RuntimeError(f"Active full-finetune parameter unexpectedly frozen: {name}")
    return len(unique_ids), sum(p.numel() for p in named.values() if p.requires_grad)


def _write_json(path: Path, data: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _save_resume_state(
    output: Path,
    rank: int,
    completed: int,
    model: nn.Module,
    optim: torch.optim.Optimizer,
    host_moments: dict[Any, Any],
    offload_adam: bool,
    ema: TrainableShardEMA,
    rng: np.random.Generator,
    flow_rng: torch.Generator,
) -> None:
    """Save per-rank FSDP2 local weight shards, AdamW moments, EMA, and RNG states atomically."""
    pending = output / "resume_latest.pending"
    live = output / "resume_latest"
    old = output / "resume_latest.old"
    if rank == 0:
        if pending.exists():
            shutil.rmtree(pending)
        pending.mkdir()
    dist.barrier()

    adam_step: dict[str, torch.Tensor] = {}
    adam_exp_avg: dict[str, torch.Tensor] = {}
    adam_exp_avg_sq: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        state = optim.state.get(param)
        if not state or "step" not in state:
            # Inactive trainable tensors (e.g. paligemma language_model.norm.weight) receive no grad.
            continue
        step_val = state["step"]
        adam_step[name] = (
            step_val.detach().cpu().clone()
            if torch.is_tensor(step_val)
            else torch.tensor(float(step_val), dtype=torch.float32)
        )
        if offload_adam:
            moments = host_moments.get(param)
            if not moments:
                raise RuntimeError(f"Missing offloaded Adam moments for {name}")
            adam_exp_avg[name] = moments["exp_avg"].detach().cpu().clone()
            adam_exp_avg_sq[name] = moments["exp_avg_sq"].detach().cpu().clone()
        else:
            adam_exp_avg[name] = _local(state["exp_avg"]).detach().cpu().clone()
            adam_exp_avg_sq[name] = _local(state["exp_avg_sq"]).detach().cpu().clone()
    if len(adam_step) < 750:
        raise RuntimeError(f"Expected >= 750 updated Adam parameters, got {len(adam_step)}")

    payload = {
        "completed_step": int(completed),
        "local_params": {
            name: _local(param.detach()).cpu().clone()
            for name, param in model.named_parameters()
        },
        "adam_step": adam_step,
        "adam_exp_avg": adam_exp_avg,
        "adam_exp_avg_sq": adam_exp_avg_sq,
        "ema_weights": {name: tensor.detach().cpu().clone() for name, tensor in ema.weights.items()},
        "py_rng": random.getstate(),
        "np_rng": rng.bit_generator.state,
        "torch_cpu_rng": torch.get_rng_state(),
        "flow_rng": flow_rng.get_state(),
    }
    torch.save(payload, pending / f"rank-{rank}.pt")
    dist.barrier()
    if rank == 0:
        if old.exists():
            shutil.rmtree(old)
        if live.exists():
            live.rename(old)
        pending.rename(live)
        if old.exists():
            shutil.rmtree(old)
    dist.barrier()


def _load_resume_state(
    output: Path,
    rank: int,
    stop_step: int,
    device: torch.device,
    model: nn.Module,
    optim: torch.optim.Optimizer,
    host_moments: dict[Any, Any],
    offload_adam: bool,
    ema: TrainableShardEMA,
    rng: np.random.Generator,
    flow_rng: torch.Generator,
) -> int:
    """Restore per-rank FSDP2 local weight shards, AdamW moments, EMA, and RNG states."""
    ckpt_path = output / "resume_latest" / f"rank-{rank}.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing resume checkpoint shard: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    completed = int(ckpt["completed_step"])
    if not 0 < completed < stop_step:
        raise ValueError(f"Invalid resume step {completed} for stop_step={stop_step}")

    with torch.no_grad():
        for name, param in model.named_parameters():
            _local(param).copy_(ckpt["local_params"][name].to(device=device, dtype=param.dtype))
        for name, tensor in ema.weights.items():
            tensor.copy_(ckpt["ema_weights"][name].to(dtype=tensor.dtype))

    host_moments.clear()
    optim.state.clear()
    for name, param in model.named_parameters():
        if not param.requires_grad or name not in ckpt["adam_step"]:
            continue
        state_dict: dict[str, Any] = {
            "step": ckpt["adam_step"][name].to(device="cpu", dtype=torch.float32).clone(),
        }
        exp_avg_cpu = ckpt["adam_exp_avg"][name].to(dtype=torch.float32)
        exp_avg_sq_cpu = ckpt["adam_exp_avg_sq"][name].to(dtype=torch.float32)
        if offload_adam:
            host_moments[param] = {
                "exp_avg": exp_avg_cpu.clone(),
                "exp_avg_sq": exp_avg_sq_cpu.clone(),
            }
        else:
            state_dict["exp_avg"] = DTensor.from_local(
                exp_avg_cpu.to(device), param.device_mesh, param.placements,
                run_check=False, shape=param.shape, stride=param.stride(),
            )
            state_dict["exp_avg_sq"] = DTensor.from_local(
                exp_avg_sq_cpu.to(device), param.device_mesh, param.placements,
                run_check=False, shape=param.shape, stride=param.stride(),
            )
        optim.state[param] = state_dict

    random.setstate(ckpt["py_rng"])
    rng.bit_generator.state = ckpt["np_rng"]
    torch.set_rng_state(ckpt["torch_cpu_rng"])
    flow_rng.set_state(ckpt["flow_rng"])
    return completed


def _load_export_weights_into_policy(cfg: Any, export_safetensors_path: Path, expected_sha256: str) -> PI05Policy:
    """Load canonical FP32 exported safetensors into a CPU PI05Policy and preserve embed/head aliasing."""
    if sha(export_safetensors_path) != expected_sha256:
        raise ValueError(f"Export weight digest mismatch: {export_safetensors_path}")
    policy = PI05Policy(cfg)
    tensors = load_file(export_safetensors_path, device="cpu")
    mapped = dict(tensors)
    tied_alias, tied_owner = TIE
    if tied_alias not in mapped and tied_owner in mapped:
        mapped[tied_alias] = mapped[tied_owner]
    expected = policy.state_dict()
    if set(mapped.keys()) != set(expected.keys()):
        missing = sorted(set(expected.keys()) - set(mapped.keys()))[:10]
        extra = sorted(set(mapped.keys()) - set(expected.keys()))[:10]
        raise RuntimeError(f"Warm-start export schema mismatch: missing={missing}, extra={extra}")
    for name, dest in expected.items():
        src = mapped[name]
        if src.shape != dest.shape or src.dtype != dest.dtype:
            raise ValueError(f"Warm-start shape/dtype mismatch on {name}: {src.shape}/{src.dtype} vs {dest.shape}/{dest.dtype}")
    policy.load_state_dict(mapped, strict=True)
    core = policy.model.paligemma_with_expert
    core.paligemma.lm_head.weight = core.paligemma.model.language_model.embed_tokens.weight
    return policy


def _seed_ema_from_export(
    model: nn.Module,
    ema: TrainableShardEMA,
    ema_safetensors_path: Path,
    expected_sha256: str,
    rank: int,
) -> None:
    """Slice canonical exported EMA weights to match each rank's FSDP2 1D Shard DTensor."""
    if sha(ema_safetensors_path) != expected_sha256:
        raise ValueError(f"Export EMA digest mismatch: {ema_safetensors_path}")
    ema_tensors = load_file(ema_safetensors_path, device="cpu")
    mapped_by_dcp: dict[str, torch.Tensor] = {
        dcp_key(canonical): tensor for canonical, tensor in ema_tensors.items()
    }
    tied_alias, tied_owner = TIE
    owner_dcp = dcp_key(tied_owner)
    alias_dcp = dcp_key(tied_alias)
    if alias_dcp not in mapped_by_dcp and owner_dcp in mapped_by_dcp:
        mapped_by_dcp[alias_dcp] = mapped_by_dcp[owner_dcp]

    seeded = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name not in mapped_by_dcp or name not in ema.weights:
            raise KeyError(f"Missing EMA tensor for warm-start parameter: {name}")
        full_tensor = mapped_by_dcp[name]
        if not isinstance(param, DTensor) or len(param.placements) != 1 or not isinstance(param.placements[0], Shard):
            raise TypeError(f"Expected 1D Shard DTensor on {name}")
        dim = param.placements[0].dim
        length = int(param.shape[dim])
        width = (length + WORLD_SIZE - 1) // WORLD_SIZE
        lo = rank * width
        hi = min(length, lo + width)
        expected_local = ema.weights[name]
        if hi <= lo:
            sliced = torch.empty_like(expected_local)
        else:
            sliced = full_tensor.narrow(dim, lo, hi - lo).detach().to(device="cpu", dtype=torch.float32, copy=True)
        if sliced.shape != expected_local.shape:
            raise ValueError(f"EMA shard shape mismatch on {name}: {sliced.shape} vs {expected_local.shape}")
        expected_local.copy_(sliced)
        seeded += 1
    if seeded < 750:
        raise RuntimeError(f"Expected >= 750 seeded EMA parameters, got {seeded}")


def _read_map(path: Path | None) -> dict[str, Any]:
    return {} if path is None else json.loads(path.read_text())


def _configuration(args: argparse.Namespace, dataset: Track3Dataset) -> dict[str, Any]:
    sidecar_sha256s = {ep: m["base_rgb_sha256"] for ep, m in dataset.manifests.items()}
    return {
        "track": 3,
        "training_mode": "fsdp2_full_fast",
        "freeze_vision_encoder": False,
        "train_expert_only": False,
        "camera_slots": list(CAMERAS),
        "active_camera_mask": [True, True, False],
        "dataset": str(args.dataset),
        "episodes": dataset.episodes,
        "stages": dataset.stages,
        "prompts": dataset.prompts,
        "state_noise_std": args.state_noise_std,
        "hand_noise_std": args.hand_noise_std,
        "zero_state_velocities": args.zero_state_velocities,
        "trim_static_frames": args.trim_static_frames,
        "trim_horizon_slots": args.trim_horizon_slots,
        "final_settle_cap": args.final_settle_cap,
        "base_cam_dropout": args.base_cam_dropout,
        "image_aug": args.image_aug,
        "init_from_export": None if args.init_from_export is None else str(args.init_from_export),
        "init_weights": args.init_weights,
        "phase_weights": FOCUS_WEIGHTS | _read_map(args.phase_weights),
        "pair_weights": parse_pair_weights(args.pair_weights),
        "base_sha256": BASE_SHA256,
        "sidecar_sha256": dataset.manifest["base_rgb_sha256"],
        "sidecar_manifest_sha256": dataset.manifest_sha256,
        "sidecar_sha256s": sidecar_sha256s,
        "sidecar_manifest_sha256s": dict(dataset.manifest_sha256s),
        "seed": args.seed,
        "total_steps": args.total_steps,
        "warmup_steps": args.warmup_steps,
        "save_steps": args.save_steps,
        "save_at_steps": [int(x) for x in args.save_at_steps.split(",") if x.strip()],
        "micro_batch_size": args.micro_batch_size,
        "grad_accum": args.grad_accum,
        "global_batch_size": WORLD_SIZE * args.micro_batch_size * args.grad_accum,
        "world_size": WORLD_SIZE,
        "offload_adam": args.offload_adam,
        "bf16_reduce": args.bf16_reduce,
        "foreach_optim": args.foreach_optim,
        "ema_every": args.ema_every,
        "lr": args.lr,
        "min_lr": MIN_LR,
        "betas": BETAS,
        "weight_decay": WEIGHT_DECAY,
        "ema_decay": args.ema_decay,
        "grad_clip": args.grad_clip,
    }


def _fsdp_training(args: argparse.Namespace, dataset: Track3Dataset, config: dict[str, Any]) -> None:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if (int(os.environ["WORLD_SIZE"]) != WORLD_SIZE or rank != local_rank
            or torch.cuda.device_count() != WORLD_SIZE):
        raise RuntimeError("Training requires a single host with four explicitly visible CUDA devices")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    try:
        mesh = init_device_mesh("cuda", (WORLD_SIZE,))
        global_batch = WORLD_SIZE * args.micro_batch_size * args.grad_accum
        if args.trim_static_frames:
            schedule, trim_stats = make_trimmed_schedule(
                dataset, args.total_steps * global_batch,
                seed=args.seed, phase_weights=config["phase_weights"],
                pair_weights=config["pair_weights"],
                horizon_slots=args.trim_horizon_slots,
                final_settle_cap=args.final_settle_cap,
            )
            if rank == 0:
                total_orig = sum(v[0] for v in trim_stats.values())
                total_kept = sum(v[1] for v in trim_stats.values())
                LOGGER.info("Trimmed static frames: kept=%d/%d (%.1f%%); per-phase=%s",
                            total_kept, total_orig, 100.0 * total_kept / max(total_orig, 1), trim_stats)
        else:
            schedule = make_balanced_schedule(
                dataset, args.total_steps * global_batch,
                seed=args.seed, phase_weights=config["phase_weights"],
            )
        stop_step = args.total_steps if args.stop_step == 0 else args.stop_step
        warm_manifest = None
        init_export_path = args.init_from_export if args.init_from_export is not None else args.warm_start_export
        if init_export_path is not None:
            warm_manifest = json.loads((init_export_path / "manifest.json").read_text())
            if warm_manifest.get("schema") != "pi05-plan-b-v1":
                raise ValueError(f"Unexpected export manifest schema: {warm_manifest.get('schema')}")
        if rank == 0:
            if args.resume or args.warm_start_export is not None:
                existing_cfg = json.loads((args.output / "train_config.json").read_text())
                expected_cfg = json.loads(json.dumps(config))
                for key in ("total_steps", "warmup_steps", "micro_batch_size", "grad_accum",
                            "lr", "ema_decay", "offload_adam", "seed", "stages",
                            "trim_static_frames", "base_cam_dropout", "zero_state_velocities"):
                    if existing_cfg.get(key) != expected_cfg.get(key):
                        raise ValueError(f"Continuation config mismatch on {key}: {existing_cfg.get(key)} != {expected_cfg.get(key)}")
                stale_pending = args.output / "resume_latest.pending"
                if stale_pending.exists():
                    shutil.rmtree(stale_pending)
            else:
                args.output.mkdir(parents=True, exist_ok=False)
                if args.init_from_export is not None:
                    src_stats = args.init_from_export / "stats.json"
                    if not src_stats.is_file():
                        src_stats = args.init_from_export.parent / "stats.json"
                    if not src_stats.is_file():
                        raise FileNotFoundError(f"Missing stats.json under {args.init_from_export}")
                    shutil.copy2(src_stats, args.output / "stats.json")
                else:
                    _write_json(args.output / "stats.json", compute_train_quantile_stats(dataset))
                _write_json(args.output / "train_config.json", config)
        dist.barrier()
        stats = json.loads((args.output / "stats.json").read_text())

        seed = args.seed + rank
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        rng_seed = seed + args.start_step if args.warm_start_export is not None else seed
        rng = np.random.default_rng(rng_seed)

        cfg = make_config(args.base_dir, device="cpu", dtype="float32", gradient_checkpointing=True)
        cfg.freeze_vision_encoder = False
        cfg.train_expert_only = False
        adapter = Track3Adapter(cfg, stats, args.base_dir / "paligemma_tokenizer.model")

        for group in ((0, 1), (2, 3)):
            if rank in group:
                if args.init_from_export is not None:
                    assert warm_manifest is not None
                    policy = _load_export_weights_into_policy(
                        cfg,
                        args.init_from_export / args.init_weights / "model.safetensors",
                        warm_manifest["models"][args.init_weights],
                    )
                    core = policy.model.paligemma_with_expert
                elif args.warm_start_export is not None:
                    assert warm_manifest is not None
                    policy = _load_export_weights_into_policy(
                        cfg,
                        args.warm_start_export / "raw" / "model.safetensors",
                        warm_manifest["models"]["raw"],
                    )
                    core = policy.model.paligemma_with_expert
                else:
                    policy, _ = load_weights(args.base_dir, cfg)
                    core = policy.model.paligemma_with_expert
                    bind_from_verified_safetensors(core, args.base_dir / "model.safetensors", BASE_SHA256)
                install_joint_boundaries(core)
            dist.barrier()

        # Freeze solely the unused gemma_expert text lm_head.weight (never called by PI05).
        dead_param = policy.model.paligemma_with_expert.gemma_expert.lm_head.weight
        dead_param.requires_grad = False
        install_base_cam_slot_dropout(policy)

        model = Flow(policy)
        reduce_dtype = torch.bfloat16 if args.bf16_reduce else torch.float32
        precision = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=reduce_dtype,
            output_dtype=torch.float32, cast_forward_inputs=False,
        )
        for pair in core._joint_pairs:
            fully_shard(pair, mesh=mesh, mp_policy=precision, reshard_after_forward=True)
            pair.register_forward_pre_hook(_cast_layer_inputs, with_kwargs=True)
        fully_shard(model, mesh=mesh, reshard_after_forward=False)

        if core.paligemma.lm_head.weight is not core.paligemma.model.language_model.embed_tokens.weight:
            raise RuntimeError("FSDP broke the embed/lm_head weight alias")
        if any(not isinstance(param, DTensor) or len(param.placements) != 1
               or not isinstance(param.placements[0], Shard) or param.dtype != torch.float32
               for param in model.parameters()):
            raise RuntimeError("Expected every FSDP parameter to be an FP32 1D Shard DTensor")

        model.train()
        trainable_params = [param for param in model.parameters() if param.requires_grad]
        optim = torch.optim.AdamW(
            trainable_params, lr=args.lr, betas=BETAS, weight_decay=WEIGHT_DECAY,
            foreach=args.foreach_optim, fused=False,
        )
        active_tensors, active_numel = _audit_full_optimizer(model, optim)
        ema = TrainableShardEMA(model, args.ema_decay, every=args.ema_every)
        host_moments: dict[Any, Any] = {}
        flow_rng = torch.Generator(device=device).manual_seed(rng_seed)
        if cfg.time_sampling_beta_beta != 1.0:
            raise RuntimeError("Deterministic inverse-CDF sampler requires beta=1")

        start_step = 0
        if args.resume:
            start_step = _load_resume_state(
                args.output, rank, stop_step, device, model, optim, host_moments,
                args.offload_adam, ema, rng, flow_rng,
            )
            dist.barrier()
        elif args.warm_start_export is not None:
            assert warm_manifest is not None
            _seed_ema_from_export(
                model, ema,
                args.warm_start_export / "ema" / "model.safetensors",
                warm_manifest["models"]["ema"],
                rank,
            )
            start_step = args.start_step
            dist.barrier()

        if rank == 0:
            LOGGER.info(
                "Fast Full Fine-Tuning ready: trainable=%d tensors (%.2fM), start=%d, stop=%d/%d, "
                "global_batch=%d (%dx%dx%d), bf16_reduce=%s, offload_adam=%s, foreach=%s, ema_every=%d, warm=%s",
                active_tensors, active_numel / 1e6, start_step, stop_step, args.total_steps,
                global_batch, WORLD_SIZE, args.micro_batch_size, args.grad_accum,
                args.bf16_reduce, args.offload_adam, args.foreach_optim, args.ema_every,
                args.warm_start_export is not None,
            )

        log_path = args.output / "train_metrics.jsonl" if rank == 0 else Path(os.devnull)
        log_mode = "a" if (args.resume or args.warm_start_export is not None) else "w"
        last_exported_step = start_step
        with log_path.open(log_mode, encoding="utf-8") as metrics:
            for update in range(start_step, stop_step):
                start = monotonic()
                used_lr = lr_for_step(update + 1, args.total_steps, args.warmup_steps, args.lr)
                if args.warm_start_export is not None:
                    used_lr *= min(1.0, (update - start_step + 1) / 20.0)
                for group in optim.param_groups:
                    group["lr"] = used_lr
                optim.zero_grad(set_to_none=True)
                local_loss = torch.zeros((), device=device)

                for micro in range(args.grad_accum):
                    base_idx = ((update * args.grad_accum + micro) * WORLD_SIZE + rank) * args.micro_batch_size
                    windows = [
                        dataset.window(schedule[base_idx + b].episode, schedule[base_idx + b].row,
                                       training=True, rng=rng)
                        for b in range(args.micro_batch_size)
                    ]
                    batch = prepare_training_batch(
                        adapter, windows, device,
                        prompts=dataset.prompts,
                        zero_state_velocities=args.zero_state_velocities,
                        hand_noise_std=args.hand_noise_std,
                        image_aug=args.image_aug,
                        rng=rng,
                    )
                    if args.base_cam_dropout > 0:
                        drop_flags = sample_base_cam_dropout_mask(
                            args.micro_batch_size, args.base_cam_dropout, rng,
                        )
                        if bool(drop_flags.any()):
                            batch["_drop_base_cam"] = torch.as_tensor(
                                drop_flags, dtype=torch.bool, device=device,
                            )
                    noise = torch.randn((args.micro_batch_size, HORIZON, cfg.max_action_dim),
                                        device=device, generator=flow_rng)
                    time = cfg.time_sampling_offset + cfg.time_sampling_scale * torch.rand(
                        (args.micro_batch_size,), device=device, generator=flow_rng,
                    ).pow(1.0 / cfg.time_sampling_beta_alpha)
                    loss = flow_mean(model(batch, noise, time), batch[ACTION_PAD])
                    local_loss += loss.detach() / args.grad_accum
                    (loss / args.grad_accum).backward()

                grad_norm = clip_sharded_gradients(model, args.grad_clip, device)
                dist.all_reduce(local_loss, op=dist.ReduceOp.AVG)
                if not torch.isfinite(local_loss).item():
                    raise FloatingPointError("Nonfinite global flow loss")

                if args.offload_adam and host_moments:
                    restore_moments(optim, host_moments)
                optim.step()
                optim.zero_grad(set_to_none=True)
                if args.offload_adam:
                    host_moments = park_moments(optim)

                ema_seconds = 0.0
                completed = update + 1
                if completed % args.ema_every == 0 or completed == stop_step:
                    ema_start = monotonic()
                    ema.update(model)
                    ema_seconds = monotonic() - ema_start

                torch.cuda.synchronize(device)
                elapsed = monotonic() - start
                if rank == 0:
                    row = {
                        "step": completed,
                        "global_loss": local_loss.item(),
                        "lr": used_lr,
                        "grad_norm": float(grad_norm.item()),
                        "seconds": elapsed,
                        "ema_seconds": ema_seconds,
                        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device),
                    }
                    metrics.write(json.dumps(row, allow_nan=False) + "\n")
                    metrics.flush()
                    LOGGER.info("step=%d loss=%.6g grad_norm=%.4f lr=%.6g seconds=%.2f",
                                completed, row["global_loss"], row["grad_norm"], used_lr, elapsed)

                save_at_set = set(config.get("save_at_steps", []))
                if (
                    ((args.save_steps > 0 and completed % args.save_steps == 0) or (completed in save_at_set))
                    and completed < args.total_steps
                ):
                    if rank == 0:
                        metrics.flush()
                    dist.barrier()
                    _export_checkpoint(model, ema, args.base_dir, args.output, f"{completed:06d}")
                    last_exported_step = completed

        dist.barrier()
        if stop_step < args.total_steps:
            if last_exported_step != stop_step:
                _export_checkpoint(model, ema, args.base_dir, args.output, f"{stop_step:06d}")
            _save_resume_state(
                args.output, rank, stop_step, model, optim, host_moments,
                args.offload_adam, ema, rng, flow_rng,
            )
            host_moments.clear()
        else:
            host_moments.clear()
            _export_checkpoint(model, ema, args.base_dir, args.output, "final")
    finally:
        dist.destroy_process_group()


def main(argv: Iterable[str] | None = None) -> None:
    """Validate CLI arguments and execute CPU dry-run or accelerated 4-GPU FSDP2 full fine-tuning."""
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run-cpu", action="store_true")
    action.add_argument("--train", action="store_true")
    parser.add_argument("--dataset", type=Path, default=DATASET_ROOT)
    parser.add_argument("--sidecar-dir", type=Path, default=None,
                        help="optional dual-camera base_rgb sidecar directory")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--episodes", nargs="+")
    parser.add_argument("--stages", type=int, nargs="+", default=list(ALL_STAGES_FULL))
    parser.add_argument("--state-noise-std", type=float, default=STATE_NOISE_STD)
    parser.add_argument("--hand-noise-std", type=float, default=0.0,
                        help="optional Gaussian std on training hand positions state[6:9]")
    parser.add_argument("--zero-state-velocities", action=argparse.BooleanOptionalAction, default=False,
                        help="zero state[:, 10:20] before normalization")
    parser.add_argument("--trim-static-frames", action=argparse.BooleanOptionalAction, default=False,
                        help="filter motionless interior frames from training sampler")
    parser.add_argument("--trim-horizon-slots", type=int, default=16,
                        help="future window in 40ms slots for static-frame trimming")
    parser.add_argument("--final-settle-cap", type=float, default=0.02,
                        help="fraction of trimmed samples allocated to final_settle")
    parser.add_argument("--base-cam-dropout", type=float, default=0.0,
                        help="per-sample probability in [0,1) of dropping base_0_rgb")
    parser.add_argument("--image-aug", action=argparse.BooleanOptionalAction, default=False,
                        help="apply lightweight per-sample visual augmentation to training RGB")
    parser.add_argument("--prompts", type=Path, help="JSON mapping of step/phase names and optional default")
    parser.add_argument("--phase-weights", type=Path, help="JSON mapping of phase weights")
    parser.add_argument("--pair-weights", type=str, default=None,
                        help="comma-separated positive per-pair sampling weights for pairs 1..N")
    parser.add_argument("--total-steps", type=int, default=2500)
    parser.add_argument("--stop-step", type=int, default=0, help="optional segment stop step (0 = run to total-steps)")
    parser.add_argument("--resume", action="store_true", help="resume from output/resume_latest")
    parser.add_argument("--warm-start-export", type=Path, help="warm-start weights & EMA from exported dir")
    parser.add_argument("--init-from-export", type=Path, help="initialize fresh run from exported weights + stats.json")
    parser.add_argument("--init-weights", choices=("ema", "raw"), default="ema",
                        help="which exported weights to load with --init-from-export")
    parser.add_argument("--start-step", type=int, default=0, help="starting optimizer step for --warm-start-export")
    parser.add_argument("--warmup-steps", type=int, default=125)
    parser.add_argument("--save-steps", type=int, default=0, help="intermediate export interval (0 disables)")
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--bf16-reduce", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--offload-adam", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--foreach-optim", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ema-every", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--save-at-steps", type=str, default="", help="Optional comma-separated explicit export steps (e.g. 1000,1250)")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, force=True,
                        format="%(asctime)s %(levelname)s %(message)s")
    if not 0 <= args.warmup_steps < args.total_steps or args.grad_accum < 1 or args.micro_batch_size < 1:
        parser.error("Require total_steps > warmup_steps >= 0, grad_accum >= 1, micro_batch_size >= 1")
    if args.stop_step < 0 or args.stop_step > args.total_steps:
        parser.error("--stop-step must lie in [0, total_steps]")
    if args.save_steps < 0 or args.ema_every < 1 or args.trim_horizon_slots < 1:
        parser.error("--save-steps must be nonnegative and --ema-every, --trim-horizon-slots >= 1")
    if not MIN_LR <= args.lr < math.inf or not 0 < args.grad_clip < math.inf:
        parser.error("lr must be finite and >= 2.5e-6; grad-clip must be finite and positive")
    if not 0 <= args.ema_decay < 1 or not 0 <= args.seed <= 2**32 - WORLD_SIZE:
        parser.error("Invalid ema-decay or seed")
    if not math.isfinite(args.final_settle_cap) or not 0.0 <= args.final_settle_cap < 0.5:
        parser.error("--final-settle-cap must lie in [0, 0.5)")
    if not math.isfinite(args.hand_noise_std) or args.hand_noise_std < 0:
        parser.error("--hand-noise-std must be finite and nonnegative")
    if not math.isfinite(args.base_cam_dropout) or not 0.0 <= args.base_cam_dropout < 1.0:
        parser.error("--base-cam-dropout must lie in [0, 1)")
    if args.dry_run_cpu and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("--dry-run-cpu requires CUDA_VISIBLE_DEVICES=''")
    if args.train:
        if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
            parser.error("CUDA is hidden; training requires the visible four-GPU session")
        if args.output is None or not args.output.resolve().is_relative_to(ROOT / "runs"):
            parser.error("--train requires a fresh --output under the Track 3 runs directory")
        init_modes = sum(bool(x) for x in (args.resume, args.warm_start_export is not None, args.init_from_export is not None))
        if init_modes > 1:
            parser.error("--resume, --warm-start-export, and --init-from-export are mutually exclusive")
        if args.resume:
            if not (args.output / "resume_latest" / "rank-0.pt").is_file():
                parser.error("--resume requires an existing output/resume_latest checkpoint")
        elif args.warm_start_export is not None:
            effective_stop = args.total_steps if args.stop_step == 0 else args.stop_step
            if not 0 < args.start_step < effective_stop:
                parser.error("--warm-start-export requires 0 < --start-step < effective stop_step")
            if not (args.output / "train_config.json").is_file():
                parser.error("--warm-start-export requires existing output/train_config.json")
            if not (args.warm_start_export / "manifest.json").is_file():
                parser.error("--warm-start-export missing manifest.json")
        elif args.init_from_export is not None:
            if args.output.exists():
                parser.error("--init-from-export requires a fresh nonexistent --output directory")
            if not (args.init_from_export / "manifest.json").is_file():
                parser.error("--init-from-export missing manifest.json")
            if not (args.init_from_export / args.init_weights / "model.safetensors").is_file():
                parser.error(f"--init-from-export missing {args.init_weights}/model.safetensors")
        elif args.output.exists():
            parser.error("Output directory already exists")

    dataset = _load_stage_dataset(args)
    config = _configuration(args, dataset)
    if args.dry_run_cpu:
        stats = compute_train_quantile_stats(dataset)
        adapter = Track3Adapter(make_config(args.base_dir), stats,
                                args.base_dir / "paligemma_tokenizer.model")
        global_batch = WORLD_SIZE * args.micro_batch_size * args.grad_accum
        if args.trim_static_frames:
            schedule, trim_stats = make_trimmed_schedule(
                dataset, max(128, args.total_steps * global_batch),
                seed=args.seed, phase_weights=config["phase_weights"],
                pair_weights=config["pair_weights"],
                horizon_slots=args.trim_horizon_slots,
                final_settle_cap=args.final_settle_cap,
            )
            total_orig = sum(v[0] for v in trim_stats.values())
            total_kept = sum(v[1] for v in trim_stats.values())
            sched_phases = sorted({ref.phase for ref in schedule})
            pair_totals = {p: sum(1 for ref in schedule if (ref.source_step - 1) // 2 + 1 == p)
                           for p in sorted({(ref.source_step - 1) // 2 + 1 for ref in schedule})}
            p3_dist = {}
            for ref in schedule:
                if (ref.source_step - 1) // 2 + 1 == 3:
                    p3_dist[ref.phase] = p3_dist.get(ref.phase, 0) + 1
            LOGGER.info("CPU trim stats (horizon=%d): kept=%d/%d (%.1f%%); sched_phases=%s; per-phase=%s",
                        args.trim_horizon_slots, total_kept, total_orig,
                        100.0 * total_kept / max(total_orig, 1), sched_phases, trim_stats)
            fs_by_pair = {
                p: f"{sum(1 for ref in schedule if (ref.source_step - 1) // 2 + 1 == p and ref.phase == 'final_settle')}/{pair_totals[p]} ({100.0 * sum(1 for ref in schedule if (ref.source_step - 1) // 2 + 1 == p and ref.phase == 'final_settle') / max(pair_totals[p], 1):.2f}%)"
                for p in pair_totals
            }
            LOGGER.info("CPU schedule distribution (total=%d): by_pair=%s; final_settle_by_pair=%s; pair3_phases=%s",
                        len(schedule), pair_totals, fs_by_pair, dict(sorted(p3_dist.items())))
        else:
            schedule = make_balanced_schedule(dataset, max(128, global_batch),
                                              seed=args.seed, phase_weights=config["phase_weights"])
        windows = [
            dataset.window(schedule[b].episode, schedule[b].row, training=True)
            for b in range(args.micro_batch_size)
        ]
        dry_rng = np.random.default_rng(args.seed)
        batch = prepare_training_batch(
            adapter, windows,
            prompts=dataset.prompts,
            zero_state_velocities=args.zero_state_velocities,
            hand_noise_std=args.hand_noise_std,
            image_aug=args.image_aug,
            rng=dry_rng,
        )
        if args.base_cam_dropout > 0:
            drop_flags = sample_base_cam_dropout_mask(args.micro_batch_size, args.base_cam_dropout, dry_rng)
            if bool(drop_flags.any()):
                batch["_drop_base_cam"] = torch.as_tensor(drop_flags, dtype=torch.bool)
        LOGGER.info("CPU dry run passed: references=%d micro_batch=%d global_batch=%d action_shape=%s",
                    len(dataset), args.micro_batch_size, global_batch, tuple(batch["action"].shape))
        return
    _fsdp_training(args, dataset, config)


if __name__ == "__main__":
    main()

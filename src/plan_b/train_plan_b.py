"""Four-rank FSDP2 full fine-tuning for the Plan B π0.5 policy."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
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
import torch
from torch import distributed as dist, nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, Shard
from torch.utils._pytree import tree_map_only

from plan_b_adapter import ACTION_PAD, BASE_SHA256, Batch, PlanBAdapter, make_config
from plan_b_data import (
    ACTION_DIM, ALL_STAGES, BASE_DIR, DATASET_ROOT, HORIZON, RANDOM_SEED, ROOT,
    PlanBDataset, Window, compute_train_quantile_stats, make_balanced_schedule,
)
from adam_moments import park as park_moments, restore as restore_moments
from formal_export import TIE, dcp_key, policy_schema, sha, write_verified_safetensors
from model_entries import training_flow
from pi05_joint import audit_optimizer, bind_from_verified_safetensors, install_joint_boundaries
from strict_adapter import load_weights

LOGGER = logging.getLogger(__name__)
WORLD_SIZE = 4
MIN_LR = 2.5e-6
BETAS = (0.9, 0.95)
WEIGHT_DECAY = 1e-10
GRAD_TRANSFER_CHUNK = 4 << 20


def prepare_training_input(adapter: PlanBAdapter, window: Window,
                           device: str | torch.device = "cpu") -> Batch:
    """Prepare a training observation and supervised targets with the shared adapter."""
    return adapter.prepare_window(window, device)


def lr_for_step(step: int, total: int, warmup: int, peak: float, minimum: float = MIN_LR) -> float:
    """Return the optimizer learning rate for a one-based update index."""
    if not 0 <= warmup < total or step < 1 or not 0 < minimum <= peak:
        raise ValueError("invalid learning-rate schedule")
    if step >= total:
        return minimum
    if warmup and step <= warmup:
        return peak * step / warmup
    start = max(1, warmup)
    phase = (step - start) / (total - start)
    return minimum + 0.5 * (peak - minimum) * (1 + math.cos(math.pi * phase))


def flow_mean(losses: torch.Tensor, pad: torch.Tensor, horizon: int = HORIZON) -> torch.Tensor:
    """Average the physical-channel flow loss per window over supervised slots."""
    valid = ~pad[:, :horizon]
    terms = losses[:, :horizon, :ACTION_DIM].float().masked_fill(~valid.unsqueeze(-1), 0)
    window_means = terms.sum(dim=(1, 2)) / (valid.sum(dim=1) * ACTION_DIM)
    return window_means.mean()


class Flow(nn.Module):
    """Place the official action-flow call behind FSDP's root forward boundary."""

    def __init__(self, policy: nn.Module) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, batch: Batch, noise: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """Evaluate per-slot and per-channel flow losses on the translated policy."""
        return training_flow(self.policy, batch, noise, time)


def _cast_joint_inputs(_module: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
    """Apply the same precision to joint inputs during forward and checkpoint replay."""
    return tree_map_only(
        torch.Tensor,
        lambda tensor: tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor,
        args,
    )


class HostGradientAccumulation:
    """Park unreduced FP32 gradients on CPU after each FSDP unit's backward.

    FSDP2 no_sync retains full unsharded gradients by default. The hook uses
    PyTorch 2.9.1's parameter-group storage to park them per unit, and returns
    each parked gradient to FSDP just before its native final reduce-scatter.
    """

    def __init__(self, model: FSDPModule) -> None:
        if torch.__version__.split("+")[0] != "2.9.1":
            raise RuntimeError("host gradient parking requires the tested PyTorch 2.9.1 FSDP2 hooks")
        self.model = model
        self.parked: dict[Any, torch.Tensor] = {}
        for module in model.modules():
            if isinstance(module, FSDPModule):
                group = module._get_fsdp_state()._fsdp_param_group
                if group is not None:
                    self._install(group)

    @torch.no_grad()
    def _add_to_device(self, grad: torch.Tensor, host: torch.Tensor) -> None:
        if grad.is_contiguous() and host.is_contiguous():
            for dst, src in zip(grad.view(-1).split(GRAD_TRANSFER_CHUNK),
                                host.view(-1).split(GRAD_TRANSFER_CHUNK), strict=True):
                dst.add_(src.to(grad.device))
        else:
            grad.add_(host.to(grad.device))

    def _install(self, group: Any) -> None:
        original = group.post_backward

        def post_backward(*args: Any) -> None:
            if group.reduce_grads:
                for param in group.fsdp_params:
                    host = self.parked.pop(param, None)
                    if host is None:
                        continue
                    unsharded = param._unsharded_param
                    current = unsharded.grad
                    if current is not None and current.dtype == torch.float32:
                        self._add_to_device(current, host)
                    else:
                        param.unsharded_accumulated_grad = host.to(unsharded.device)
                original(*args)
                return
            original(*args)
            for param in group.fsdp_params:
                unsharded = getattr(param, "_unsharded_param", None)
                if unsharded is None:
                    continue
                gradient = param.unsharded_accumulated_grad
                if gradient is None:
                    gradient = unsharded.grad
                if gradient is not None:
                    host = gradient.detach().to(device="cpu", dtype=torch.float32, copy=True)
                    if param in self.parked:
                        self.parked[param].add_(host)
                    else:
                        self.parked[param] = host
                    param.unsharded_accumulated_grad = None
                    unsharded.grad = None

        group.post_backward = post_backward

    def start_micro_step(self, final: bool) -> None:
        """Enable native gradient communication on the final micro-step only."""
        self.model.set_requires_gradient_sync(final)

    def finish(self) -> None:
        """Verify the final backward consumed every parked gradient."""
        if self.parked:
            raise RuntimeError("final FSDP backward did not reduce all parked gradients")


def clip_sharded_gradients(model: nn.Module, maximum: float,
                           device: str | torch.device) -> torch.Tensor:
    """Clip all local gradient shards against a single global L2 norm."""
    local_squares = torch.zeros((), device=device)
    shards = []
    for param in model.parameters():
        if param.grad is not None:
            if not isinstance(param.grad, DTensor):
                raise TypeError("expected a reduced FSDP gradient shard")
            grad = param.grad.to_local()
            shards.append(grad)
            local_squares += grad.detach().float().norm().square()
    dist.all_reduce(local_squares)
    norm = local_squares.sqrt()
    if not shards or not torch.isfinite(norm).item():
        raise FloatingPointError("missing or nonfinite reduced gradients")
    factor = (maximum / (norm + 1e-6)).clamp(max=1.0)
    for grad in shards:
        grad.mul_(factor)
    return norm


def _local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


class ShardEMA:
    """Maintain one CPU float32 EMA copy of the parameter shards owned by a rank."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must lie in [0,1)")
        self.decay = decay
        self.weights = {
            name: _local(param.detach()).to(device="cpu", dtype=torch.float32, copy=True)
            for name, param in model.named_parameters()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update the local FP32 EMA once after a committed optimizer step."""
        for name, param in model.named_parameters():
            current = _local(param.detach()).to(device="cpu", dtype=torch.float32)
            self.weights[name].lerp_(current, 1 - self.decay)


def gather_cpu_shards(tensor: DTensor, local: torch.Tensor,
                      group: dist.ProcessGroup) -> torch.Tensor | None:
    """Gather one parameter on CPU rank zero and reverse uneven shard padding."""
    placement, = tensor.placements
    if not isinstance(placement, Shard):
        raise TypeError("expected one-dimensional FSDP sharding")
    dim = placement.dim
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    length = tensor.shape[dim]
    width = (length + world - 1) // world
    if not length:
        return torch.empty(tensor.shape, dtype=local.dtype) if rank == 0 else None
    shape = list(tensor.shape)
    shape[dim] = width
    shard = local.contiguous()
    if shard.shape[dim] != width:
        shard = torch.zeros(shape, dtype=local.dtype)
        shard.narrow(dim, 0, local.shape[dim]).copy_(local)
    received = [torch.empty_like(shard) for _ in range(world)] if rank == 0 else None
    dist.gather(shard, gather_list=received, dst=0, group=group)
    if received is None:
        return None
    pieces = [part.narrow(dim, 0, max(0, min(width, length - idx * width)))
              for idx, part in enumerate(received)]
    return torch.cat(pieces, dim=dim).contiguous()


def _export_checkpoint(model: nn.Module, ema: ShardEMA, base: Path, output: Path, tag: str) -> None:
    rank = dist.get_rank()
    group = dist.new_group(backend="gloo", timeout=timedelta(minutes=60))
    pending = output / f"export-{tag}.pending"
    stats, config, metrics = ("stats.json", "train_config.json", "train_metrics.jsonl")
    if rank == 0:
        pending.mkdir(exist_ok=False)
        for name in (stats, config, metrics):
            shutil.copy2(output / name, pending / name)
    state = model.state_dict()
    schema = policy_schema(base)
    mapped = {dcp_key(canonical) for canonical in schema}
    if set(state) != mapped:
        raise RuntimeError(f"canonical export coverage mismatch: {sorted(set(state) ^ mapped)[:20]}")
    tied_alias, tied_owner = TIE
    digests: dict[str, str] = {}
    for variant in ("raw", "ema"):
        canonical_state = {}
        for canonical in sorted(schema):
            if canonical == tied_alias:
                continue
            key = dcp_key(canonical)
            tensor = state[key]
            if isinstance(tensor, DTensor):
                ema_key = dcp_key(tied_alias) if canonical == tied_owner and key not in ema.weights else key
                shard = ema.weights[ema_key] if variant == "ema" and ema_key in ema.weights else _local(tensor).cpu()
                full = gather_cpu_shards(tensor, shard, group)
            else:
                full = tensor.cpu() if rank == 0 else None
            if full is not None:
                dtype, shape = schema[canonical]
                if full.dtype != dtype or tuple(full.shape) != shape:
                    raise RuntimeError(f"canonical export shape or dtype mismatch: {canonical}")
                canonical_state[canonical] = full.contiguous()
        if rank == 0:
            folder = pending / variant
            folder.mkdir()
            digests[variant] = write_verified_safetensors(
                canonical_state, {tied_alias: tied_owner}, folder / "model.safetensors",
            )
        del canonical_state
        dist.barrier(group)
    if rank == 0:
        _write_json(pending / "manifest.json", {
            "schema": "pi05-plan-b-v1", "models": digests,
            "stats_sha256": sha(pending / stats),
            "train_config_sha256": sha(pending / config),
            "train_metrics_sha256": sha(pending / metrics),
        })
        pending.rename(output / f"export-{tag}")
    dist.barrier(group)
    dist.destroy_process_group(group)


def _write_json(path: Path, data: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _read_map(path: Path | None) -> dict[str, Any]:
    return {} if path is None else json.loads(path.read_text())


def _configuration(args: argparse.Namespace, dataset: PlanBDataset) -> dict[str, Any]:
    return {
        "dataset": str(args.dataset), "episodes": dataset.episodes, "stages": dataset.stages,
        "prompts": dataset.prompts, "state_noise_std": args.state_noise_std,
        "phase_weights": _read_map(args.phase_weights), "base_sha256": BASE_SHA256,
        "seed": args.seed, "total_steps": args.total_steps, "warmup_steps": args.warmup_steps,
        "save_steps": args.save_steps,
        "grad_accum": args.grad_accum, "global_batch_size": WORLD_SIZE * args.grad_accum,
        "micro_batch_size": 1, "world_size": WORLD_SIZE, "lr": args.lr, "min_lr": MIN_LR,
        "betas": BETAS, "weight_decay": WEIGHT_DECAY, "ema_decay": args.ema_decay,
        "grad_clip": args.grad_clip,
    }


def _fsdp_training(args: argparse.Namespace, dataset: PlanBDataset, config: dict[str, Any]) -> None:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if (int(os.environ["WORLD_SIZE"]) != WORLD_SIZE or rank != local_rank
            or torch.cuda.device_count() != WORLD_SIZE):
        raise RuntimeError("training requires a single host with four explicitly visible CUDA devices")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    try:
        mesh = init_device_mesh("cuda", (WORLD_SIZE,))
        schedule = make_balanced_schedule(
            dataset, args.total_steps * WORLD_SIZE * args.grad_accum,
            seed=args.seed, phase_weights=config["phase_weights"],
        )
        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=False)
            _write_json(args.output / "stats.json", compute_train_quantile_stats(dataset))
            _write_json(args.output / "train_config.json", config)
        dist.barrier()
        stats = json.loads((args.output / "stats.json").read_text())

        seed = args.seed + rank
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        cfg = make_config(args.base_dir, device="cpu", dtype="float32", gradient_checkpointing=True)
        cfg.freeze_vision_encoder = False
        cfg.train_expert_only = False
        adapter = PlanBAdapter(cfg, stats, args.base_dir / "paligemma_tokenizer.model")
        for owner in range(WORLD_SIZE):
            if owner == rank:
                policy, _ = load_weights(args.base_dir, cfg)
                core = policy.model.paligemma_with_expert
                bind_from_verified_safetensors(core, args.base_dir / "model.safetensors", BASE_SHA256)
                install_joint_boundaries(core)
            dist.barrier()
        model = Flow(policy)
        precision = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                        output_dtype=torch.float32, cast_forward_inputs=False)
        for pair in core._joint_pairs:
            fully_shard(pair, mesh=mesh, mp_policy=precision, reshard_after_forward=True)
            # FSDP skips its input cast when a checkpoint re-enters during pre-backward.
            pair.register_forward_pre_hook(_cast_joint_inputs)
        fully_shard(model, mesh=mesh, reshard_after_forward=False)
        if core.paligemma.lm_head.weight is not core.paligemma.model.language_model.embed_tokens.weight:
            raise RuntimeError("FSDP broke the weight alias")
        if any(not isinstance(param, DTensor) or len(param.placements) != 1
               or not isinstance(param.placements[0], Shard) or param.dtype != torch.float32
               for param in model.parameters()):
            raise RuntimeError("expected every optimizer parameter to be an FP32 FSDP shard")
        model.train()
        optim = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=BETAS,
                                  weight_decay=WEIGHT_DECAY, foreach=False, fused=False)
        audit_optimizer(model, optim)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optim, lambda idx: lr_for_step(idx + 1, args.total_steps,
                                           args.warmup_steps, args.lr) / args.lr,
        )
        accumulation = HostGradientAccumulation(model) if args.grad_accum > 1 else None
        ema = ShardEMA(model, args.ema_decay)
        host_moments: dict[Any, Any] = {}
        flow_rng = torch.Generator(device=device).manual_seed(seed)
        if cfg.time_sampling_beta_beta != 1.0:
            raise RuntimeError("deterministic inverse-CDF sampler requires beta=1")
        log_path = args.output / "train_metrics.jsonl" if rank == 0 else Path(os.devnull)
        with log_path.open("w", encoding="utf-8") as metrics:
            for update in range(args.total_steps):
                start = monotonic()
                used_lr = optim.param_groups[0]["lr"]
                optim.zero_grad(set_to_none=True)
                local_loss = torch.zeros((), device=device)
                for micro in range(args.grad_accum):
                    if accumulation is not None:
                        accumulation.start_micro_step(micro + 1 == args.grad_accum)
                    idx = (update * args.grad_accum + micro) * WORLD_SIZE + rank
                    ref = schedule[idx]
                    window = dataset.window(ref.episode, ref.row, training=True, rng=rng)
                    batch = prepare_training_input(adapter, window, device)
                    noise = torch.randn((1, HORIZON, cfg.max_action_dim), device=device, generator=flow_rng)
                    time = cfg.time_sampling_offset + cfg.time_sampling_scale * torch.rand(
                        (1,), device=device, generator=flow_rng,
                    ).pow(1.0 / cfg.time_sampling_beta_alpha)
                    loss = flow_mean(model(batch, noise, time), batch[ACTION_PAD])
                    local_loss += loss.detach() / args.grad_accum
                    (loss / args.grad_accum).backward()
                if accumulation is not None:
                    accumulation.finish()
                grad_norm = clip_sharded_gradients(model, args.grad_clip, device)
                dist.all_reduce(local_loss, op=dist.ReduceOp.AVG)
                if not torch.isfinite(local_loss).item():
                    raise FloatingPointError("nonfinite global flow loss")
                restore_moments(optim, host_moments)
                optim.step()
                scheduler.step()
                optim.zero_grad(set_to_none=True)
                host_moments = park_moments(optim)
                ema_start = monotonic()
                ema.update(model)
                torch.cuda.synchronize(device)
                elapsed = monotonic() - start
                if rank == 0:
                    row = {
                        "step": update + 1, "global_loss": local_loss.item(), "lr": used_lr,
                        "grad_norm": grad_norm.item(), "seconds": elapsed,
                        "ema_seconds": monotonic() - ema_start,
                        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device),
                    }
                    metrics.write(json.dumps(row, allow_nan=False) + "\n")
                    metrics.flush()
                    LOGGER.info("step=%d loss=%.6g lr=%.6g seconds=%.2f",
                                update + 1, row["global_loss"], used_lr, elapsed)
                completed = update + 1
                if args.save_steps > 0 and completed % args.save_steps == 0 and completed < args.total_steps:
                    if rank == 0:
                        metrics.flush()
                    dist.barrier()
                    _export_checkpoint(model, ema, args.base_dir, args.output, f"{completed:06d}")
        host_moments.clear()
        dist.barrier()
        _export_checkpoint(model, ema, args.base_dir, args.output, "final")
    finally:
        dist.destroy_process_group()


def main(argv: Iterable[str] | None = None) -> None:
    """Validate arguments and run an explicitly selected CPU dry run or FSDP2 train."""
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run-cpu", action="store_true")
    action.add_argument("--train", action="store_true")
    parser.add_argument("--dataset", type=Path, default=DATASET_ROOT)
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--episodes", nargs="+")
    parser.add_argument("--stages", type=int, nargs="+", default=list(ALL_STAGES))
    parser.add_argument("--state-noise-std", type=float, default=0.003)
    parser.add_argument("--prompts", type=Path, help="JSON mapping of phase names and optional default")
    parser.add_argument("--phase-weights", type=Path, help="JSON mapping of phase weights")
    parser.add_argument("--total-steps", type=int, default=400)
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--save-steps", type=int, default=0, help="intermediate export interval (0 disables)")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, force=True,
                        format="%(asctime)s %(levelname)s %(message)s")
    if not 0 <= args.warmup_steps < args.total_steps or args.grad_accum < 1:
        parser.error("require total_steps > warmup_steps >= 0 and grad_accum >= 1")
    if args.save_steps < 0:
        parser.error("--save-steps must be nonnegative")
    if not MIN_LR <= args.lr < math.inf or not 0 < args.grad_clip < math.inf:
        parser.error("lr must be finite and >= 2.5e-6; grad-clip must be finite and positive")
    if not 0 <= args.ema_decay < 1 or not 0 <= args.seed <= 2**32 - WORLD_SIZE:
        parser.error("invalid decay or seed")
    if args.dry_run_cpu and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("--dry-run-cpu requires CUDA_VISIBLE_DEVICES=''")
    if args.train:
        if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
            parser.error("CUDA is hidden; training requires the authorized four-GPU session")
        if args.output is None or not args.output.resolve().is_relative_to(ROOT / "runs"):
            parser.error("--train requires a fresh --output under the Plan B runs directory")
        if args.output.exists():
            parser.error("output directory already exists")
    dataset = PlanBDataset(args.episodes, args.stages, root=args.dataset,
                           state_noise_std=args.state_noise_std,
                           prompts=_read_map(args.prompts), seed=args.seed)
    config = _configuration(args, dataset)
    if args.dry_run_cpu:
        stats = compute_train_quantile_stats(dataset)
        adapter = PlanBAdapter(make_config(args.base_dir), stats,
                               args.base_dir / "paligemma_tokenizer.model")
        schedule = make_balanced_schedule(dataset, max(64, WORLD_SIZE * args.grad_accum),
                                          seed=args.seed, phase_weights=config["phase_weights"])
        window = dataset.window(schedule[0].episode, schedule[0].row, training=True)
        batch = prepare_training_input(adapter, window)
        LOGGER.info("CPU dry run passed: references=%d first=%s action_shape=%s",
                    len(dataset), window.ref, tuple(batch["action"].shape))
        return
    _fsdp_training(args, dataset, config)


if __name__ == "__main__":
    main()

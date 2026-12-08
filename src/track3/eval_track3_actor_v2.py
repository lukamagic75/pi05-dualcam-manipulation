"""Serve dual-camera π0.5 physical action chunks with `(step, phase)` prompts and optional velocity zeroing."""
from __future__ import annotations

import argparse
import base64
import binascii
import contextlib
import copy
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import struct
import sys
from typing import Any, BinaryIO

import numpy as np
import torch

import eval_track3_actor as base_actor
from eval_track3_actor import Actor as BaseActor, SCHEMA, load_export, query_noise
from plan_b_data import BASE_DIR, EXECUTION_STEPS, RANDOM_SEED, STATE_DIM, instruction_for
from track3_adapter import CAMERAS
from track3_data import HEIGHT, WIDTH
from train_track3_full_fast import install_base_cam_slot_dropout

LOGGER = logging.getLogger(__name__)
COMPOSITE_KEY_RE = re.compile(r"^step_\d+_.+$")


def _repeat_past_key_values(past_key_values: Any, repeats: int) -> Any:
    """Expand B=1 prefix KV cache tensors along batch dimension to `repeats`."""
    if repeats == 1:
        return past_key_values
    if isinstance(past_key_values, (tuple, list)):
        repeated = [
            tuple(t.repeat(repeats, *([1] * (t.ndim - 1))) for t in layer_kv)
            for layer_kv in past_key_values
        ]
        return type(past_key_values)(repeated)
    pkv = copy.deepcopy(past_key_values)
    if hasattr(pkv, "batch_repeat_interleave"):
        pkv.batch_repeat_interleave(repeats)
        return pkv
    if hasattr(pkv, "layers"):
        for layer in pkv.layers:
            if hasattr(layer, "keys") and isinstance(layer.keys, torch.Tensor):
                layer.keys = layer.keys.repeat(repeats, *([1] * (layer.keys.ndim - 1)))
            if hasattr(layer, "values") and isinstance(layer.values, torch.Tensor):
                layer.values = layer.values.repeat(repeats, *([1] * (layer.values.ndim - 1)))
        return pkv
    if hasattr(pkv, "key_cache") and hasattr(pkv, "value_cache"):
        pkv.key_cache = [
            k.repeat(repeats, *([1] * (k.ndim - 1))) for k in pkv.key_cache
        ]
        pkv.value_cache = [
            v.repeat(repeats, *([1] * (v.ndim - 1))) for v in pkv.value_cache
        ]
        return pkv
    raise TypeError(f"Unsupported past_key_values type for batching: {type(past_key_values)!r}")


@torch.inference_mode()
def _predict_action_chunk_batched(
    policy: Any,
    batch: dict[str, Any],
    noises: list[torch.Tensor],
) -> torch.Tensor:
    """Predict action chunks for multiple noise draws by sharing one prefix KV cache."""
    if len(noises) == 1:
        return policy.predict_action_chunk(batch, noise=noises[0])
    if policy.model._rtc_enabled():
        LOGGER.warning("RTC enabled; falling back to sequential noise draws")
        return torch.cat([policy.predict_action_chunk(batch, noise=n) for n in noises], dim=0)

    from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks
    from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    policy.eval()
    images, img_masks = policy._preprocess_images(batch)
    tokens = batch[OBS_LANGUAGE_TOKENS]
    masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

    model = policy.model
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, tokens, masks)
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)
    model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"

    _, past_key_values = model.paligemma_with_expert.forward(
        attention_mask=prefix_att_2d_masks_4d,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )

    k = len(noises)
    try:
        past_key_values_k = _repeat_past_key_values(past_key_values, k)
    except TypeError as exc:
        LOGGER.warning("%s; falling back to sequential noise draws", exc)
        return torch.cat([policy.predict_action_chunk(batch, noise=n) for n in noises], dim=0)

    x_t = torch.cat(noises, dim=0)
    prefix_pad_masks_k = prefix_pad_masks.expand(k, -1).contiguous()
    num_steps = model.config.num_inference_steps
    dt = -1.0 / num_steps
    for step in range(num_steps):
        time = 1.0 + step * dt
        time_tensor = torch.tensor(time, dtype=torch.float32, device=tokens.device).expand(k)
        v_t = model.denoise_step(
            prefix_pad_masks=prefix_pad_masks_k,
            past_key_values=past_key_values_k,
            x_t=x_t,
            timestep=time_tensor,
        )
        x_t = x_t + dt * v_t

    original_action_dim = policy.config.output_features[ACTION].shape[0]
    return x_t[:, :, :original_action_dim]


def resolve_prompt(cfg: dict, phase: str | None, source_step: int | None) -> str:
    """Resolve composite `(source_step, phase)` prompt with clean fallbacks."""
    prompts = cfg.get("prompts") or {}
    if source_step is not None and phase:
        composite = f"step_{source_step}_{phase}"
        if composite in prompts:
            return prompts[composite]
    if phase and phase in prompts:
        return prompts[phase]
    if source_step is not None:
        step_key = f"step_{source_step}"
        if step_key in prompts:
            return prompts[step_key]
        pair_key = f"pair_{(source_step - 1) // 2 + 1}"
        if pair_key in prompts:
            return prompts[pair_key]
    return instruction_for(cfg["stages"], prompts, phase)


class Actor(BaseActor):
    """Infer one open-loop execution chunk per simulation observation with Option A conditioning."""

    def __init__(self, loaded, device: str, seed: int, noise_avg: int, *,
                 drop_base_cam: bool = False) -> None:
        super().__init__(loaded, device, seed, noise_avg)
        self.drop_base_cam = drop_base_cam
        # Install the dropout hook unconditionally so persistent reuse can toggle drop_base_cam on reset.
        install_base_cam_slot_dropout(self.loaded.model)

    @torch.inference_mode()
    def predict(self, wrist: np.ndarray, base: np.ndarray, state: np.ndarray, index: int,
                phase: str | None = None, source_step: int | None = None) -> np.ndarray:
        """Decode the first eight physical actions using composite prompts and batched noise draws."""
        cfg = self.loaded.config
        prompt = resolve_prompt(cfg, phase, source_step)
        state_in = state.copy()
        if cfg.get("zero_state_velocities"):
            state_in[10:20] = 0.0
        batch = self.loaded.adapter.prepare_batch(
            wrist[None], state_in[None], [prompt], base_rgb=base[None], device=self.device,
        )
        if self.drop_base_cam:
            batch["_drop_base_cam"] = torch.ones((1,), dtype=torch.bool, device=self.device)
        noises = [
            query_noise(self.seed, index, ensemble_idx=i, device=self.device)
            for i in range(self.noise_avg)
        ]
        draws = _predict_action_chunk_batched(self.loaded.model, batch, noises)
        physical = self.loaded.adapter.decode_execution(draws.float().mean(0), state)
        return physical.numpy()


def _build_receipt(actor: Actor | None) -> dict[str, Any]:
    """Construct the Track 3 startup receipt with composite prompt flags enabled when present."""
    dummy = actor is None
    cfg = {"stages": [1, 2]} if dummy else actor.loaded.config
    digest = hashlib.sha256(b"track3-cpu-hold-position-v1").hexdigest() if dummy else actor.loaded.model_sha256
    prompts = cfg.get("prompts") or {}
    step_prompts = sorted(k for k in prompts if k.startswith("step_"))
    phase_prompts = sorted((set(prompts) - set(step_prompts)) - {"default"})
    if any(COMPOSITE_KEY_RE.match(k) for k in prompts):
        phase_prompts = phase_prompts or ["composite"]
        step_prompts = step_prompts or ["composite"]
    return {
        "schema": SCHEMA,
        "dummy": dummy,
        "model_sha256": digest,
        "stages": cfg["stages"],
        "camera_slots": list(CAMERAS),
        "phase_prompts": phase_prompts,
        "step_prompts": step_prompts,
    }


def serve_v2(source: BinaryIO, output: BinaryIO, actor: Actor | None) -> None:
    """Serve dual-camera inference with optional `reset` control frames for persistent reuse."""
    dummy = actor is None
    receipt = _build_receipt(actor)
    base_actor.actor_ref._send(output, receipt)
    index = 0
    while header := source.read(1):
        size = struct.unpack("!I", header + base_actor.actor_ref._read_exact(source, 3))[0]
        if not 0 < size <= base_actor.actor_ref.WIRE_MAX_BYTES:
            raise ValueError("Invalid actor frame length")
        try:
            req = json.loads(base_actor.actor_ref._read_exact(source, size))
            if req.get("cmd") == "reset":
                index = 0
                if actor is not None:
                    if "drop_base_cam" in req:
                        actor.drop_base_cam = bool(req["drop_base_cam"])
                    if "base_seed" in req:
                        actor.seed = int(req["base_seed"])
                    if "noise_avg" in req:
                        noise_avg = int(req["noise_avg"])
                        if noise_avg < 1:
                            raise ValueError("noise_avg must be positive")
                        actor.noise_avg = noise_avg
                LOGGER.info(
                    "Actor reset for next rollout (drop_base_cam=%s, seed=%s, noise_avg=%s)",
                    False if actor is None else actor.drop_base_cam,
                    RANDOM_SEED if actor is None else actor.seed,
                    1 if actor is None else actor.noise_avg,
                )
                base_actor.actor_ref._send(output, {"cmd": "reset_ok", "receipt": receipt})
                continue
            if req["rgb_hw"] != [HEIGHT, WIDTH] or type(req["query_idx"]) is not int or req["query_idx"] != index:
                raise ValueError("Invalid image shape or query index")
            images = [
                np.frombuffer(base64.b64decode(req[key], validate=True), np.uint8).reshape(HEIGHT, WIDTH, 3)
                for key in ("rgb", "base_rgb")
            ]
            state = np.asarray(req["state"], dtype=np.float32)
            if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
                raise ValueError("Invalid physical state")
            if dummy:
                hold = state[:10].copy()
                hold[6:9] = hold[6:9].clip(0, 1)
                hold[9] = 0
                action = np.tile(hold, (EXECUTION_STEPS, 1))
            else:
                action = actor.predict(*images, state, index, req.get("phase"), req.get("source_step"))
            if action.shape != (8, 10) or not np.isfinite(action).all():
                raise ValueError("Invalid action chunk")
            base_actor.actor_ref._send(output, {
                "query_idx": index,
                "action": action.tolist(),
                "rgb_sha256": hashlib.sha256(images[0]).hexdigest(),
                "base_rgb_sha256": hashlib.sha256(images[1]).hexdigest(),
            })
            index += 1
        except (KeyError, TypeError, ValueError, RuntimeError, binascii.Error) as exc:
            base_actor.actor_ref._send(output, {"error": str(exc)})
            raise


def main() -> None:
    """Open the persistent Option A V2 actor in dummy CPU or strict checkpoint mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dummy", action="store_true")
    mode.add_argument("--export", type=Path)
    parser.add_argument("--weights", choices=["raw", "ema"], default="raw")
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--base-seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--noise-avg", type=int, default=1)
    parser.add_argument("--drop-base-cam", action="store_true",
                        help="drop base_0_rgb to evaluate single-wrist fallback")
    args = parser.parse_args()
    if args.dummy and (args.device != "cpu" or os.environ.get("CUDA_VISIBLE_DEVICES") != ""):
        parser.error("The dummy actor requires CPU and hidden CUDA")
    logging.basicConfig(level=logging.INFO)
    output = sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        actor = None if args.dummy else Actor(
            load_export(args.export, args.weights, args.device),
            args.device, args.base_seed, args.noise_avg,
            drop_base_cam=args.drop_base_cam,
        )
        serve_v2(sys.stdin.buffer, output, actor)


if __name__ == "__main__":
    main()

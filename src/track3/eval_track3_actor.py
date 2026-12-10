"""Serve dual-camera π0.5 physical action chunks over framed SSH stdio."""
from __future__ import annotations

import argparse
import base64
import binascii
import contextlib
import hashlib
import json
import logging
import os
from pathlib import Path
import struct
import sys
from typing import Any, BinaryIO

from track3_data import HEIGHT, WIDTH, reference_module
from track3_adapter import CAMERAS, Track3Adapter, make_config
import numpy as np
import torch
from plan_b_data import BASE_DIR, EXECUTION_STEPS, RANDOM_SEED, STATE_DIM, instruction_for

actor_ref = reference_module("eval_plan_b_actor")
actor_ref.make_config = make_config
actor_ref.PlanBAdapter = Track3Adapter
ENSEMBLE_STRIDE = 1 << 20
SCHEMA = "plan-b-dualcam-actor-v1"
LOGGER = logging.getLogger(__name__)


def query_noise(base_seed: int, query_idx: int, *, ensemble_idx: int = 0,
                device: str | torch.device = "cpu") -> torch.Tensor:
    """Draw query-local noise from non-overlapping low-32-bit seed bands.

    Args:
        base_seed: Experiment seed.
        query_idx: Zero-based index within a band of 2**20 queries.
        ensemble_idx: Independent ensemble member in the range 0..4095.
        device: Destination for the CPU-generated tensor.

    Returns:
        The reference actor's float32 noise tensor for the adjusted seed.
    """
    if not (0 <= query_idx < ENSEMBLE_STRIDE and 0 <= ensemble_idx < (1 << 32) // ENSEMBLE_STRIDE):
        raise ValueError("Query or ensemble index outside reserved seed range")
    return actor_ref.query_noise(base_seed + ensemble_idx * ENSEMBLE_STRIDE, query_idx, device=device)


def load_export(export: Path, weights: str, device: str, base_dir: Path = BASE_DIR) -> Any:
    """Strictly load the verified Track 3 raw or EMA canonical artifact."""
    config = json.loads((export / "train_config.json").read_text())
    if (config.get("track") != 3 or config.get("camera_slots") != list(CAMERAS)
            or config.get("active_camera_mask") != [True, True, False]):
        raise ValueError("Export is missing the trained dual-camera contract")
    return actor_ref.load_export(export, weights, device, base_dir)


class Actor:
    """Infer one open-loop execution chunk per simulation observation."""

    def __init__(self, loaded: Any, device: str, seed: int, noise_avg: int) -> None:
        if noise_avg < 1:
            raise ValueError("noise_avg must be positive")
        self.loaded, self.device, self.seed, self.noise_avg = loaded, device, seed, noise_avg

    @torch.inference_mode()
    def predict(self, wrist: np.ndarray, base: np.ndarray, state: np.ndarray, index: int,
                phase: str | None = None, source_step: int | None = None) -> np.ndarray:
        """Decode the first eight physical actions using query-local deterministic noise."""
        cfg = self.loaded.config
        prompts = cfg.get("prompts") or {}
        step_key = f"step_{source_step}" if source_step is not None else ""
        if step_key in prompts and (phase or "") not in prompts:
            prompt = prompts[step_key]
        else:
            prompt = instruction_for(cfg["stages"], prompts, phase)
        batch = self.loaded.adapter.prepare_batch(wrist[None], state[None], [prompt],
                                                  base_rgb=base[None], device=self.device)
        draws = [self.loaded.model.predict_action_chunk(
            batch, noise=query_noise(self.seed, index, ensemble_idx=i, device=self.device))
            for i in range(self.noise_avg)]
        physical = self.loaded.adapter.decode_execution(torch.stack(draws).float().mean(0)[0], state)
        return physical.numpy()


def serve(source: BinaryIO, output: BinaryIO, actor: Actor | None) -> None:
    """Read consecutive two-camera frames, acknowledge both digests and emit actions."""
    dummy = actor is None
    cfg = {"stages": [1, 2]} if dummy else actor.loaded.config
    digest = hashlib.sha256(b"track3-cpu-hold-position-v1").hexdigest() if dummy else actor.loaded.model_sha256
    prompts = cfg.get("prompts") or {}
    step_prompts = sorted(k for k in prompts if k.startswith("step_"))
    phase_prompts = sorted((set(prompts) - set(step_prompts)) - {"default"})
    actor_ref._send(output, {"schema": SCHEMA, "dummy": dummy, "model_sha256": digest,
                             "stages": cfg["stages"], "camera_slots": list(CAMERAS),
                             "phase_prompts": phase_prompts, "step_prompts": step_prompts})
    index = 0
    while header := source.read(1):
        size = struct.unpack("!I", header + actor_ref._read_exact(source, 3))[0]
        if not 0 < size <= actor_ref.WIRE_MAX_BYTES:
            raise ValueError("Invalid actor frame length")
        try:
            req = json.loads(actor_ref._read_exact(source, size))
            if req["rgb_hw"] != [HEIGHT, WIDTH] or type(req["query_idx"]) is not int or req["query_idx"] != index:
                raise ValueError("Invalid image shape or query index")
            images = [np.frombuffer(base64.b64decode(req[key], validate=True), np.uint8)
                      .reshape(HEIGHT, WIDTH, 3) for key in ("rgb", "base_rgb")]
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
            actor_ref._send(output, {"query_idx": index, "action": action.tolist(),
                                    "rgb_sha256": hashlib.sha256(images[0]).hexdigest(),
                                    "base_rgb_sha256": hashlib.sha256(images[1]).hexdigest()})
            index += 1
        except (KeyError, TypeError, ValueError, RuntimeError, binascii.Error) as exc:
            actor_ref._send(output, {"error": str(exc)})
            raise


def main() -> None:
    """Open the persistent actor in dummy CPU or strict checkpoint mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dummy", action="store_true")
    mode.add_argument("--export", type=Path)
    parser.add_argument("--weights", choices=["raw", "ema"], default="raw")
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--base-seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--noise-avg", type=int, default=1)
    args = parser.parse_args()
    if args.dummy and (args.device != "cpu" or os.environ.get("CUDA_VISIBLE_DEVICES") != ""):
        parser.error("The dummy actor requires CPU and hidden CUDA")
    logging.basicConfig(level=logging.INFO)
    output = sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        actor = None if args.dummy else Actor(load_export(args.export, args.weights, args.device),
                                              args.device, args.base_seed, args.noise_avg)
        serve(sys.stdin.buffer, output, actor)


if __name__ == "__main__":
    main()

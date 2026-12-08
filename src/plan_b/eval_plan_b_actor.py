"""Serve Plan B wrist-image inference over a framed stdin/stdout stream (e.g. SSH)."""

from __future__ import annotations

import argparse
import base64
import binascii
import contextlib
from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import struct
import sys
from typing import BinaryIO, Any

import numpy as np
import torch

from plan_b_adapter import PlanBAdapter, Batch, make_config
from plan_b_data import (
    ACTION_DIM, BASE_DIR, HORIZON, RANDOM_SEED, STATE_DIM, instruction_for,
)
from actor_full import load_exact_tensors
from formal_export import TIE
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

LOGGER = logging.getLogger(__name__)
WIRE_MAX_BYTES = 2 << 20
NOISE_STRIDE = 1 << 32


@dataclass(frozen=True, slots=True)
class LoadedActor:
    """A strictly loaded vanilla policy and its frozen processor settings."""

    model: PI05Policy
    adapter: PlanBAdapter
    config: dict[str, Any]
    model_sha256: str


def _sha(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_export(export: Path, weights: str, device: str, base_dir: Path = BASE_DIR) -> LoadedActor:
    """Load a finalized raw or EMA export and verify its weights and stats digests."""
    if weights not in {"raw", "ema"}:
        raise ValueError("weights must be raw or ema")
    info = json.loads((export / "manifest.json").read_text())
    stats_path, config_path = export / "stats.json", export / "train_config.json"
    model_path = export / weights / "model.safetensors"
    if info["schema"] != "pi05-plan-b-v1":
        raise ValueError("unsupported Plan B export schema")
    digest = _sha(model_path)
    if (digest != info["models"][weights] or _sha(stats_path) != info["stats_sha256"]
            or _sha(config_path) != info["train_config_sha256"]):
        raise ValueError("export model, stats or config digest mismatch")
    cfg = make_config(base_dir, device="cpu", dtype="float32", gradient_checkpointing=False)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("requested CUDA device is unavailable")
    model = PI05Policy(cfg)
    load_exact_tensors(model, model_path, dict([TIE]))
    core = model.model.paligemma_with_expert
    if device.startswith("cuda"):
        core.to_bfloat16_for_selected_params("bfloat16")
    model = model.to(device).eval()
    core.paligemma.lm_head.weight = core.paligemma.model.language_model.embed_tokens.weight
    adapter = PlanBAdapter(cfg, json.loads(stats_path.read_text()), base_dir / "paligemma_tokenizer.model")
    return LoadedActor(model, adapter, json.loads(config_path.read_text()), digest)


def query_noise(
    base_seed: int, query_idx: int, *, ensemble_idx: int = 0,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Generate query-local CPU noise with a disjoint seed band for extra samples."""
    if not 0 <= query_idx < NOISE_STRIDE or ensemble_idx < 0:
        raise ValueError("invalid query or ensemble index")
    seed = base_seed + query_idx + ensemble_idx * NOISE_STRIDE
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((1, HORIZON, 32), generator=generator, dtype=torch.float32).to(device)


def prepare_actor_input(
    adapter: PlanBAdapter, rgb: np.ndarray, state: np.ndarray, task: str,
    device: str | torch.device = "cpu",
) -> Batch:
    """Prepare the same image, language tokens and normalized state used in training."""
    return adapter.prepare_batch(rgb[None], state[None], [task], device=device)


class PlanBActor:
    """Predict a physical eight-action chunk for each successive query."""

    def __init__(self, export: LoadedActor, device: str, base_seed: int,
                 noise_avg: int = 1) -> None:
        if noise_avg < 1:
            raise ValueError("noise_avg must be positive")
        self.export = export
        self.device = device
        self.base_seed = base_seed
        self.noise_avg = noise_avg
        self.query_idx = 0

    @torch.inference_mode()
    def predict(self, rgb: np.ndarray, state: np.ndarray, phase: str | None = None) -> np.ndarray:
        """Sample independent flow draws and decode their mean at the current state."""
        task = instruction_for(self.export.config["stages"], self.export.config.get("prompts"), phase)
        batch = prepare_actor_input(self.export.adapter, rgb, state, task, self.device)
        draws = [
            self.export.model.predict_action_chunk(
                batch, noise=query_noise(self.base_seed, self.query_idx,
                                         ensemble_idx=idx, device=self.device),
            )
            for idx in range(self.noise_avg)
        ]
        predicted = torch.stack(draws).float().mean(dim=0)[0]
        physical = self.export.adapter.decode_execution(predicted, state)
        self.query_idx += 1
        return physical.numpy()


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("truncated frame")
    return data


def _send(stream: BinaryIO, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    stream.write(struct.pack("!I", len(encoded)))
    stream.write(encoded)
    stream.flush()


def serve(actor: PlanBActor, source: BinaryIO, output: BinaryIO) -> None:
    """Process framed observation requests until the input stream closes."""
    config = actor.export.config
    _send(output, {"schema": "plan-b-actor-v1", "model_sha256": actor.export.model_sha256,
                   "stages": config["stages"],
                   "phase_prompts": sorted(set(config.get("prompts") or {}) - {"default"})})
    while header := source.read(1):
        size = struct.unpack("!I", header + _read_exact(source, 3))[0]
        if not 0 < size <= WIRE_MAX_BYTES:
            raise ValueError("invalid actor request size")
        try:
            request = json.loads(_read_exact(source, size))
            height, width = request["rgb_hw"]
            if (type(height) is not int or type(width) is not int
                    or not 0 < height <= 640 or not 0 < width <= 640):
                raise ValueError("invalid RGB dimensions")
            image = base64.b64decode(request["rgb"], validate=True)
            rgb = np.frombuffer(image, dtype=np.uint8).reshape(height, width, 3).copy()
            state = np.asarray(request["state"], dtype=np.float32)
            phase = request.get("phase")
            if (state.shape != (STATE_DIM,) or not np.isfinite(state).all()
                    or (phase is not None and not isinstance(phase, str))):
                raise ValueError("invalid observation")
            index = actor.query_idx
            if request["query_idx"] != index:
                raise ValueError(f"expected query index {index}")
            action = actor.predict(rgb, state, phase)
            if action.shape != (8, ACTION_DIM) or not np.isfinite(action).all():
                raise ValueError("invalid physical action chunk")
            _send(output, {"query_idx": index, "action": action.tolist()})
        except (KeyError, TypeError, ValueError, RuntimeError, binascii.Error) as exc:
            LOGGER.error("query %d failed: %s", actor.query_idx, exc)
            _send(output, {"error": str(exc)})
            return


def main() -> None:
    """Start a Plan B actor on CPU or one explicitly selected GPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--weights", choices=("raw", "ema"), default="ema")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--base-seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--noise-avg", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    out = sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        export = load_export(args.export, args.weights, args.device, args.base_dir)
        serve(PlanBActor(export, args.device, args.base_seed, args.noise_avg), sys.stdin.buffer, out)


if __name__ == "__main__":
    main()

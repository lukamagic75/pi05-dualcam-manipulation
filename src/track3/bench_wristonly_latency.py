"""Measure single-wrist (`--drop-base-cam`) vs dual-cam inference latency on remote GPU host GPU."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from eval_track3_actor import load_export  # noqa: E402
from eval_track3_actor_v2 import Actor  # noqa: E402
from plan_b_data import BASE_DIR, RANDOM_SEED  # noqa: E402
from track3_data import HEIGHT, WIDTH  # noqa: E402


def _bench_case(
    actor: Actor,
    wrist: np.ndarray,
    base: np.ndarray,
    state: np.ndarray,
    *,
    drop_base_cam: bool,
    noise_avg: int,
    warmup: int,
    iters: int,
) -> dict[str, float | bool | int]:
    actor.drop_base_cam = drop_base_cam
    actor.noise_avg = noise_avg
    for idx in range(warmup):
        actor.predict(wrist, base, state, idx, phase="pick_pregrasp", source_step=1)
    torch.cuda.synchronize(actor.device)

    times_ms: list[float] = []
    for idx in range(iters):
        torch.cuda.synchronize(actor.device)
        t0 = time.perf_counter()
        actor.predict(wrist, base, state, warmup + idx, phase="pick_pregrasp", source_step=1)
        torch.cuda.synchronize(actor.device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    max_ms = float(arr.max())
    return {
        "drop_base_cam": drop_base_cam,
        "noise_avg": noise_avg,
        "warmup": warmup,
        "iters": iters,
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(p50_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "max_ms": round(max_ms, 2),
        "effective_chunk_hz": round(1000.0 / mean_ms, 2),
        "fits_commit8_320ms": bool(p95_ms < 320.0),
        "fits_commit4_160ms": bool(p95_ms < 160.0),
        "fits_40ms_per_step": bool(p95_ms < 40.0),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--weights", choices=["raw", "ema"], default="raw")
    p.add_argument("--base-dir", type=Path, default=BASE_DIR)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    loaded = load_export(args.export, args.weights, args.device, args.base_dir)
    actor = Actor(loaded, args.device, RANDOM_SEED, 1, drop_base_cam=True)
    rng = np.random.default_rng(RANDOM_SEED)
    wrist = rng.integers(0, 256, size=(HEIGHT, WIDTH, 3), dtype=np.uint8)
    base = rng.integers(0, 256, size=(HEIGHT, WIDTH, 3), dtype=np.uint8)
    state = np.zeros((20,), dtype=np.float32)

    cases = [
        _bench_case(actor, wrist, base, state, drop_base_cam=True, noise_avg=1, warmup=args.warmup, iters=args.iters),
        _bench_case(actor, wrist, base, state, drop_base_cam=True, noise_avg=2, warmup=args.warmup, iters=args.iters),
        _bench_case(actor, wrist, base, state, drop_base_cam=True, noise_avg=4, warmup=args.warmup, iters=args.iters),
        _bench_case(actor, wrist, base, state, drop_base_cam=False, noise_avg=4, warmup=args.warmup, iters=args.iters),
    ]
    out = {
        "schema": "pi05-wristonly-latency-v1",
        "export": str(args.export),
        "weights": args.weights,
        "gpu_name": torch.cuda.get_device_name(args.device),
        "num_inference_steps": int(loaded.model.config.num_inference_steps),
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

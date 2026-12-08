"""Measure fixed-noise flow loss and actual sampled physical actions on held windows."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import json
import os
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eval_plan_b_actor import load_export, query_noise
from plan_b_adapter import ACTION_PAD
from plan_b_data import (
    ALL_STAGES, ARM_DIM, BASE_DIR, DATASET_ROOT, EXECUTION_STEPS, HORIZON, PROBE_PHASES,
    RANDOM_SEED, PlanBDataset, SampleRef, instruction_for,
)
from train_plan_b import flow_mean, training_flow

LOGGER = logging.getLogger(__name__)
ARM_NAMES = tuple(f"J{idx}" for idx in range(1, 7))
HAND_NAMES = ("F1", "F2", "F3")


def select_probe_windows(dataset: PlanBDataset, rows: list[dict[str, Any]] | None = None,
                         per_phase: int = 3) -> list[SampleRef]:
    """Select deterministic probe rows and require row 0 and all named phases."""
    if per_phase < 1:
        raise ValueError("per-phase must be positive")
    refs = dataset.references()
    by_address = {(ref.episode, ref.row): ref for ref in refs}
    if rows is None:
        groups = defaultdict(list)
        for ref in refs:
            if ref.phase in PROBE_PHASES:
                groups[ref.phase].append(ref)
        chosen = [ref for ref in refs if ref.row == 0]
        for phase in PROBE_PHASES:
            pool = groups[phase]
            if pool:
                for idx in np.linspace(0, len(pool) - 1, min(len(pool), per_phase), dtype=int):
                    chosen.append(pool[idx])
    else:
        addresses = [(item["episode"], item["row"]) for item in rows]
        missing_rows = set(addresses) - by_address.keys()
        if missing_rows:
            raise ValueError(f"probe rows outside the requested dataset scope: {sorted(missing_rows)}")
        chosen = [by_address[key] for key in addresses]
    chosen = list(dict.fromkeys(chosen))
    missing = set(PROBE_PHASES) - {wp.phase for wp in chosen}
    if missing or not any(ref.row == 0 for ref in chosen):
        raise ValueError(f"probe must cover row 0 and named phases; missing phases: {sorted(missing)}")
    return chosen


class _Metrics:
    def __init__(self) -> None:
        self.flow = np.zeros(2, dtype=np.float64)
        self.abs_error = np.zeros(9, dtype=np.float64)
        self.square_error = np.zeros(9, dtype=np.float64)
        self.physical_slots = self.windows = 0

    def add(self, flow: tuple[float, float], errors: np.ndarray) -> None:
        """Accumulate window-level flow and slot-level physical error statistics."""
        self.flow += flow
        self.abs_error += np.abs(errors).sum(axis=0)
        self.square_error += np.square(errors).sum(axis=0)
        self.physical_slots += len(errors)
        self.windows += 1

    def summary(self) -> dict[str, Any]:
        """Return J1–J6 errors in degrees and F1–F3 MAE in logical channel units."""
        mae = self.abs_error / self.physical_slots
        rmse = np.sqrt(self.square_error[:ARM_DIM] / self.physical_slots)
        return {
            "windows": self.windows, "physical_slots": self.physical_slots,
            "flow_mse_50": float(self.flow[0] / self.windows),
            "flow_mse_8": float(self.flow[1] / self.windows),
            "arm_mae_deg": dict(zip(ARM_NAMES, mae[:ARM_DIM].tolist(), strict=True)),
            "arm_rmse_deg": dict(zip(ARM_NAMES, rmse.tolist(), strict=True)),
            "finger_mae_logical": dict(zip(HAND_NAMES, mae[ARM_DIM:].tolist(), strict=True)),
        }


@torch.inference_mode()
def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    """Run both open-loop probes with one frozen training normalizer and model."""
    dataset = PlanBDataset(args.episodes, args.stages, root=args.dataset)
    explicit = json.loads(args.windows.read_text()) if args.windows is not None else None
    refs = select_probe_windows(dataset, explicit, args.per_phase)
    loaded = load_export(args.export, args.weights, args.device, args.base_dir)
    fixed_noise = query_noise(args.seed, 0, device=args.device)
    time = torch.tensor([args.flow_time], dtype=torch.float32, device=args.device)
    overall = _Metrics()
    by_phase = defaultdict(_Metrics)
    by_stage = defaultdict(_Metrics)
    per_window = []
    for idx, ref in enumerate(refs):
        window = dataset.window(ref.episode, ref.row)
        task = instruction_for(loaded.config["stages"], loaded.config.get("prompts"), ref.phase)
        batch = loaded.adapter.prepare_window(replace(window, task=task), args.device)
        terms = training_flow(loaded.model, batch, fixed_noise, time)
        pad = batch[ACTION_PAD]
        flow = (flow_mean(terms, pad, HORIZON).item(),
                flow_mean(terms, pad, EXECUTION_STEPS).item())
        noise = query_noise(args.seed, idx, ensemble_idx=1, device=args.device)
        normalized = loaded.model.predict_action_chunk(batch, noise=noise)[0]
        physical = loaded.adapter.decode_execution(normalized, window.raw_state).numpy()
        valid = window.action_mask[:EXECUTION_STEPS]
        error = (physical[valid, :9] - window.abs_action[:EXECUTION_STEPS][valid, :9]).astype(np.float64)
        error[:, :ARM_DIM] = np.rad2deg(error[:, :ARM_DIM])
        if not np.isfinite(error).all() or not np.isfinite(flow).all():
            raise FloatingPointError(f"nonfinite open-loop error at {ref}")
        for accumulator in (overall, by_phase[ref.phase], by_stage[ref.source_step]):
            accumulator.add(flow, error)
        per_window.append({
            "episode": ref.episode, "row": ref.row, "phase": ref.phase,
            "source_step": ref.source_step, "time_s": window.time_s, "valid_50": int(window.action_mask.sum()),
            "valid_8": int(valid.sum()), "flow_mse_50": flow[0], "flow_mse_8": flow[1],
            "physical_seed": args.seed + idx + (1 << 32),
        })
        LOGGER.info("episode=%s row=%d phase=%s fixed_flow_mse=%.6g", ref.episode, ref.row, ref.phase, flow[0])
    trained = set(loaded.config["episodes"])
    return {
        "schema": "pi05-plan-b-openloop-v1", "model_sha256": loaded.model_sha256,
        "weights": args.weights, "flow_seed": args.seed, "flow_time": args.flow_time,
        "flow_reduction": "mean per window over valid physical channels and slots",
        "physical_reduction": "joint error pooled over valid execution slots",
        "dataset": str(args.dataset), "episodes": dataset.episodes,
        "overlap_with_training_episodes": sorted(set(dataset.episodes) & trained),
        "overall": overall.summary(),
        "by_source_step": {key: val.summary() for key, val in sorted(by_stage.items())},
        "by_phase": {key: val.summary() for key, val in sorted(by_phase.items())},
        "windows": per_window,
    }


def main() -> None:
    """Run a deterministic CPU or single-GPU open-loop evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weights", choices=("raw", "ema"), default="ema")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--dataset", type=Path, default=DATASET_ROOT)
    parser.add_argument("--episodes", nargs="+", default=["train_131_000"])
    parser.add_argument("--stages", type=int, nargs="+", default=list(ALL_STAGES))
    parser.add_argument("--windows", type=Path, help="JSON list of {episode, row} entries")
    parser.add_argument("--per-phase", type=int, default=3)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--flow-time", type=float, default=0.5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    if not 0 < args.flow_time <= 1:
        parser.error("flow-time must be in (0,1]")
    if args.output.exists():
        parser.error("output already exists")
    result = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()

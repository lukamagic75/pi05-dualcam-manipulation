"""Run Track 3 MuJoCo evaluations in parallel across multiple Dell GPUs with persistent actors."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import os
import logging
import multiprocessing
from pathlib import Path
import shutil
import sys
import time
from typing import Any

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from track3_data import ROOT
import run_track3_eval as base_eval
import run_track3_eval_v2 as v2_eval

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EvalJob:
    """Single closed-loop evaluation job specification."""

    case: str
    weights: str
    drop_base_cam: bool
    subdir: str


def parse_spec(spec: str) -> EvalJob:
    """Parse `--spec` string (`case:weights[:drop[:subdir]]`) into an `EvalJob`."""
    parts = spec.split(":")
    if len(parts) not in (2, 3, 4):
        raise ValueError(f"Invalid --spec '{spec}'; expected case:weights[:drop[:subdir]]")
    case = parts[0].strip()
    weights = parts[1].strip()
    if weights not in ("raw", "ema"):
        raise ValueError(f"Invalid weights '{weights}' in --spec '{spec}'; expected raw or ema")
    drop = False
    if len(parts) >= 3 and parts[2].strip():
        token = parts[2].strip().lower()
        if token in ("drop", "true", "1", "wristonly"):
            drop = True
        elif token in ("keep", "false", "0", "dual"):
            drop = False
        else:
            raise ValueError(f"Invalid drop flag '{parts[2]}' in --spec '{spec}'")
    default_subdir = f"{case}_{weights}" + ("_wristonly" if drop else "")
    subdir = parts[3].strip() if len(parts) == 4 and parts[3].strip() else default_subdir
    return EvalJob(case=case, weights=weights, drop_base_cam=drop, subdir=subdir)


def build_jobs(
    cases: list[str],
    weights_list: list[str],
    drop_base_cam: bool,
    specs: list[str],
) -> list[EvalJob]:
    """Build ordered list of unique evaluation jobs from `--cases`/`--weights` and `--spec`."""
    jobs: list[EvalJob] = []
    seen_subdirs: set[str] = set()
    if cases:
        for case in cases:
            for weights in weights_list:
                subdir = f"{case}_{weights}" + ("_wristonly" if drop_base_cam else "")
                jobs.append(EvalJob(case=case, weights=weights, drop_base_cam=drop_base_cam, subdir=subdir))
    for spec in specs:
        jobs.append(parse_spec(spec))
    if not jobs:
        raise ValueError("No evaluation jobs specified; pass --cases and/or --spec")
    for job in jobs:
        if job.subdir in seen_subdirs:
            raise ValueError(f"Duplicate output subdir '{job.subdir}' across jobs")
        seen_subdirs.add(job.subdir)
    return jobs


def assign_jobs_to_gpu_batches(
    jobs: list[EvalJob],
    gpus: list[str],
) -> dict[str, list[tuple[str, list[EvalJob]]]]:
    """Assign jobs to GPUs grouped by `weights` so each batch loads weights only once."""
    by_weights: dict[str, list[EvalJob]] = defaultdict(list)
    for job in jobs:
        by_weights[job.weights].append(job)

    weight_groups = sorted(by_weights.items(), key=lambda item: -len(item[1]))
    gpu_batches: dict[str, list[tuple[str, list[EvalJob]]]] = {g: [] for g in gpus}

    if len(gpus) >= len(weight_groups):
        # Give each weight group at least 1 GPU, then allocate remaining GPUs to largest groups.
        alloc: dict[str, list[str]] = {w: [gpus[i]] for i, (w, _) in enumerate(weight_groups)}
        remaining_gpus = gpus[len(weight_groups):]
        for gpu in remaining_gpus:
            target_w = max(
                weight_groups,
                key=lambda item: len(item[1]) / len(alloc[item[0]]),
            )[0]
            alloc[target_w].append(gpu)
        for weights, group_jobs in weight_groups:
            assigned_gpus = alloc[weights]
            per_gpu: dict[str, list[EvalJob]] = {g: [] for g in assigned_gpus}
            for idx, job in enumerate(group_jobs):
                per_gpu[assigned_gpus[idx % len(assigned_gpus)]].append(job)
            for gpu, batch_jobs in per_gpu.items():
                if batch_jobs:
                    gpu_batches[gpu].append((weights, batch_jobs))
    else:
        for idx, (weights, group_jobs) in enumerate(weight_groups):
            gpu = gpus[idx % len(gpus)]
            gpu_batches[gpu].append((weights, group_jobs))

    return {g: b for g, b in gpu_batches.items() if b}


def _summarize_report(job: EvalJob, gpu: str, wall_s: float, report: dict[str, Any]) -> dict[str, Any]:
    """Extract key metrics from a completed evaluation report without inventing missing fields."""
    tier1 = report.get("tier_1") or {}
    tier2 = report.get("tier_2") or {}
    views = report.get("dualcam_verification") or {}
    return {
        "subdir": job.subdir,
        "case": job.case,
        "weights": job.weights,
        "drop_base_cam": job.drop_base_cam,
        "gpu": gpu,
        "status": "ok",
        "wall_s": round(wall_s, 2),
        "tier_1_passed": tier1.get("passed"),
        "tier_2_passed": tier2.get("passed"),
        "first_pass_s": tier1.get("first_pass_s"),
        "opposing_frames": tier1.get("opposing_frames"),
        "preclose_position_mm": tier2.get("preclose_position_mm"),
        "preclose_long_side_yaw_deg": tier2.get("preclose_long_side_yaw_deg"),
        "lift_end_mm": tier2.get("lift_end_mm"),
        "end_xy_mm": tier2.get("end_xy_mm"),
        "first_failure": report.get("first_failure"),
        "stop_reason": report.get("stop_reason"),
        "end_s": report.get("end_s"),
        "query_count": views.get("query_count"),
        "verify_mode": views.get("mode"),
        "error": None,
    }


def _run_gpu_worker(
    gpu: str,
    batches: list[tuple[str, list[EvalJob]]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run all weight batches assigned to one Dell GPU inside an isolated spawned process."""
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s [GPU {gpu}] %(levelname)s %(message)s")
    output_root = Path(config["output_root"])
    registration = Path(config["registration"]) if config["registration"] else None
    results: list[dict[str, Any]] = []

    for weights, batch_jobs in batches:
        log_path = output_root / f"actor_gpu{gpu}_{weights}.log"
        proc = None
        receipt: dict[str, Any] | None = None
        try:
            with log_path.open("ab") as log_stream:
                for idx, job in enumerate(batch_jobs):
                    job_start = time.monotonic()
                    job_dir = output_root / job.subdir
                    if config["overwrite"] and job_dir.exists():
                        shutil.rmtree(job_dir)
                    try:
                        if proc is None:
                            t0 = time.monotonic()
                            proc, receipt = v2_eval.open_persistent_actor_process(
                                host=config["host"],
                                cuda_visible_device=gpu,
                                weights=weights,
                                actor_device="cuda:0",
                                noise_avg=config["noise_avg"],
                                base_seed=config["base_seed"],
                                drop_base_cam=job.drop_base_cam,
                                export=config["export"],
                                log=log_stream,
                                actor_timeout=config["actor_timeout"],
                                dummy=False,
                            )
                            LOGGER.info(
                                "Loaded %s weights on GPU %s in %.1fs (batch=%d jobs)",
                                weights,
                                gpu,
                                time.monotonic() - t0,
                                len(batch_jobs),
                            )
                        else:
                            t0 = time.monotonic()
                            receipt = v2_eval.reset_persistent_actor(
                                proc,
                                drop_base_cam=job.drop_base_cam,
                                base_seed=config["base_seed"],
                                noise_avg=config["noise_avg"],
                                timeout_s=config["actor_timeout"],
                            )
                            LOGGER.info(
                                "Reset GPU %s actor for %s (drop_base_cam=%s) in %.2fs",
                                gpu,
                                job.subdir,
                                job.drop_base_cam,
                                time.monotonic() - t0,
                            )

                        assert receipt is not None
                        report = v2_eval.run_single_case_with_process(
                            proc,
                            receipt,
                            output=job_dir,
                            case=job.case,
                            registration=registration,
                            stop_after_pair=config["stop_after_pair"],
                            max_seconds=config["max_seconds"],
                            base_seed=config["base_seed"],
                            noise_avg=config["noise_avg"],
                            commit=config["commit"],
                            actor_timeout=config["actor_timeout"],
                            dummy=False,
                            verify_mode=config["verify_mode"],
                            expected_sha256=config["expected_sha256"],
                        )
                        wall_s = time.monotonic() - job_start
                        results.append(_summarize_report(job, gpu, wall_s, report))
                        LOGGER.info(
                            "Finished %s in %.1fs (t1=%s, t2=%s, stop=%s)",
                            job.subdir,
                            wall_s,
                            results[-1]["tier_1_passed"],
                            results[-1]["tier_2_passed"],
                            results[-1]["stop_reason"],
                        )
                    except Exception as exc:
                        wall_s = time.monotonic() - job_start
                        LOGGER.exception("Job %s failed on GPU %s", job.subdir, gpu)
                        results.append({
                            "subdir": job.subdir,
                            "case": job.case,
                            "weights": job.weights,
                            "drop_base_cam": job.drop_base_cam,
                            "gpu": gpu,
                            "status": "error",
                            "wall_s": round(wall_s, 2),
                            "error": str(exc),
                        })
                        if proc is not None:
                            v2_eval.close_persistent_actor_process(proc, check_returncode=False)
                            proc = None
                            receipt = None
        finally:
            if proc is not None:
                v2_eval.close_persistent_actor_process(proc, check_returncode=False)
    return results


def main() -> None:
    """Launch multi-GPU parallel closed-loop evaluations and write `PARALLEL_SUMMARY.json`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", required=True, help="Dell export directory path")
    parser.add_argument("--output-root", type=Path, required=True, help="Mac output root under workspace")
    parser.add_argument("--cases", nargs="*", default=[], help="Case names to combine with --weights")
    parser.add_argument("--weights", nargs="+", choices=["raw", "ema"], default=["raw"],
                        help="Weights variants for --cases")
    parser.add_argument("--drop-base-cam", action="store_true",
                        help="Mask base_0_rgb for all --cases jobs")
    parser.add_argument("--spec", action="append", default=[],
                        help="Explicit job spec case:weights[:drop[:subdir]] (repeatable)")
    parser.add_argument("--registration", type=Path, help="Held-out pose registration JSON for dev_* cases")
    parser.add_argument("--gpus", default="0,1,2,3", help="Comma-separated Dell CUDA device IDs")
    parser.add_argument("--verify-mode", choices=["full", "queries", "none"], default="none",
                        help="Post-rollout verification level (default: none for fast parallel eval)")
    parser.add_argument("--noise-avg", type=int, default=4)
    parser.add_argument("--commit", type=int, choices=range(1, base_eval.ev.COMMIT + 1), default=base_eval.ev.COMMIT)
    parser.add_argument("--stop-after-pair", type=int, choices=[1, 2, 3, 4], default=1)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--host", default=os.environ.get("PI05_REMOTE_HOST", "gpu-server"))
    parser.add_argument("--actor-timeout", type=float, default=600.0)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--overwrite", action="store_true", help="Remove existing job subdirs before running")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    output_root = args.output_root.resolve()
    if not output_root.is_relative_to(ROOT.resolve()):
        parser.error(f"--output-root must live inside {ROOT}")
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus or not all(g in {"0", "1", "2", "3"} for g in gpus):
        parser.error(f"Invalid --gpus '{args.gpus}'; expected subset of 0,1,2,3")
    if args.registration is not None and not args.registration.resolve().is_file():
        parser.error(f"Missing --registration file: {args.registration}")

    jobs = build_jobs(args.cases, args.weights, args.drop_base_cam, args.spec)
    output_root.mkdir(parents=True, exist_ok=True)
    gpu_batches = assign_jobs_to_gpu_batches(jobs, gpus)
    LOGGER.info(
        "Dispatching %d jobs across %d GPUs (%s), verify_mode=%s",
        len(jobs),
        len(gpu_batches),
        {g: [(w, [j.subdir for j in bj]) for w, bj in b] for g, b in gpu_batches.items()},
        args.verify_mode,
    )

    worker_cfg = {
        "export": args.export,
        "output_root": str(output_root),
        "registration": str(args.registration.resolve()) if args.registration else None,
        "verify_mode": args.verify_mode,
        "noise_avg": args.noise_avg,
        "commit": args.commit,
        "stop_after_pair": args.stop_after_pair,
        "max_seconds": args.max_seconds,
        "base_seed": args.base_seed,
        "host": args.host,
        "actor_timeout": args.actor_timeout,
        "expected_sha256": args.expected_sha256,
        "overwrite": args.overwrite,
    }

    t_start = time.monotonic()
    ctx = multiprocessing.get_context("spawn")
    all_results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=len(gpu_batches), mp_context=ctx) as pool:
        futures = [
            pool.submit(_run_gpu_worker, gpu, batches, worker_cfg)
            for gpu, batches in gpu_batches.items()
        ]
        for fut in futures:
            all_results.extend(fut.result())

    order = {job.subdir: idx for idx, job in enumerate(jobs)}
    all_results.sort(key=lambda r: order.get(r["subdir"], 999999))
    total_wall_s = round(time.monotonic() - t_start, 2)
    ok_count = sum(1 for r in all_results if r["status"] == "ok")
    err_count = len(all_results) - ok_count

    summary = {
        "schema": "pi05-track3-parallel-eval-v1",
        "export": args.export,
        "verify_mode": args.verify_mode,
        "noise_avg": args.noise_avg,
        "commit": args.commit,
        "gpus_used": list(gpu_batches.keys()),
        "total_jobs": len(jobs),
        "succeeded": ok_count,
        "failed": err_count,
        "total_wall_s": total_wall_s,
        "results": all_results,
    }
    summary_path = output_root / "PARALLEL_SUMMARY.json"
    pending = summary_path.with_suffix(".pending")
    pending.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    pending.replace(summary_path)

    LOGGER.info("Parallel eval done in %.1fs: %d/%d succeeded -> %s", total_wall_s, ok_count, len(jobs), summary_path)
    for r in all_results:
        LOGGER.info(
            "  %-28s gpu=%s status=%s wall=%.1fs t1=%s t2=%s stop=%s err=%s",
            r["subdir"],
            r["gpu"],
            r["status"],
            r["wall_s"],
            r.get("tier_1_passed"),
            r.get("tier_2_passed"),
            r.get("stop_reason"),
            r.get("error"),
        )
    if err_count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

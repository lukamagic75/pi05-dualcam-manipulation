"""Non-blocking full 8-stage (Pairs 1-4) physical evaluation harness for Stage 2 π0.5."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import os
import logging
import multiprocessing
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from export_dualcam_sidecar import HEIGHT, ROOT, WIDTH  # noqa: E402
import run_track3_eval as base_eval  # noqa: E402
import run_track3_eval_v2 as v2_eval  # noqa: E402

ev = base_eval.ev
eight_step = ev.eight_step
from common import observe_state  # noqa: E402
from retarget import AssemblyGrasp  # noqa: E402

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Full8Job:
    """One non-blocking full-8 or isolated-pair evaluation job."""

    case: str
    mode: str  # "continuous" or "isolated"
    start_pair: int
    end_pair: int
    subdir: str


class DummyActor:
    """Pure Mac CPU dummy policy holding position for smoke testing."""

    def __init__(self, commit: int = 8) -> None:
        self.commit = commit
        self.base_image: np.ndarray | None = None
        self.query_idx = 0

    def predict(self, rgb: np.ndarray, state: np.ndarray) -> np.ndarray:
        assert rgb.ndim == 3 and self.base_image is not None
        self.base_image = None
        self.query_idx += 1
        return np.tile(np.asarray(state[:10], dtype=np.float32), (8, 1))


def parse_job_spec(raw: str) -> Full8Job:
    """Parse `case:continuous:1-4` or `case:isolated:2` job specification."""
    parts = [p.strip() for p in raw.split(":")]
    if len(parts) not in {3, 4}:
        raise ValueError(f"Invalid job spec '{raw}'; expected case:mode:range[:subdir]")
    case, mode, rng = parts[0], parts[1], parts[2]
    if mode == "continuous":
        if "-" in rng:
            a, b = rng.split("-", 1)
            sp, ep = int(a), int(b)
        else:
            sp, ep = 1, int(rng)
        if not (1 <= sp <= ep <= 4):
            raise ValueError(f"Invalid pair range in '{raw}'")
        default_sub = f"{case}_continuous_p{sp}_{ep}"
    elif mode == "isolated":
        p = int(rng)
        if p not in {2, 3, 4}:
            raise ValueError(f"Isolated pair must be 2, 3, or 4 in '{raw}'")
        sp = ep = p
        default_sub = f"{case}_isolated_pair{p}"
    else:
        raise ValueError(f"Unknown mode '{mode}' in '{raw}'")
    subdir = parts[3] if len(parts) == 4 and parts[3] else default_sub
    return Full8Job(case=case, mode=mode, start_pair=sp, end_pair=ep, subdir=subdir)


def _save_keyframes(tiles: list[tuple[str, Image.Image]], out_path: Path) -> None:
    """Write a 4-column panoramic-above-wrist contact sheet."""
    if not tiles:
        return
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    tw, th = 320, 240
    canvas = Image.new("RGB", (cols * tw, rows * th), (232, 237, 242))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, img) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0, y0 = c * tw, r * th
        canvas.paste(img, (x0, y0))
        draw.rectangle([x0, y0, x0 + tw - 1, y0 + 18], fill=(24, 28, 36))
        draw.text((x0 + 6, y0 + 3), label[:44], fill=(245, 248, 250))
    canvas.save(out_path)


def _capture_tile(base_ren: Any, wrist_ren: Any, data: Any) -> Image.Image:
    """Render stacked panoramic-above-wrist 320x240 RGB tile."""
    base_img = Image.fromarray(base_ren.render(data)).resize((320, 120), Image.Resampling.BILINEAR)
    wrist_img = Image.fromarray(wrist_ren.render(data)).resize((320, 120), Image.Resampling.BILINEAR)
    tile = Image.new("RGB", (320, 240))
    tile.paste(base_img, (0, 0))
    tile.paste(wrist_img, (0, 120))
    return tile


def _build_physical_grade(
    official: dict[str, Any],
    stage: dict[str, Any],
    stage_initial_z: float,
    true_peak_z: float,
) -> dict[str, Any]:
    """Compute non-nominal-clock physical completion metrics alongside official gates."""
    cfg = stage["config"]
    g = official["gates"]
    true_lift_mm = float((true_peak_z - stage_initial_z) * 1000.0)
    min_lift_mm = float(cfg["minimum_lift_m"] * 1000.0)
    final_z_err_mm = float(abs(official["final_xyz_m"][2] - official["target_xyz_m"][2]) * 1000.0)
    lift_phys = bool(true_lift_mm >= min_lift_mm)
    phys_pass = bool(
        lift_phys
        and g["target_xy"]
        and g["target_z_and_orientation"]
        and g["supported_release"]
        and g["stable"]
        and g["contact_limits"]
        and g["no_solver_warning"]
    )
    return {
        "stage": official["stage"],
        "source_steps": official["source_steps"],
        "object_body": cfg["object_body"],
        "stage_initial_z_m": float(stage_initial_z),
        "peak_z_m": float(true_peak_z),
        "true_max_lift_mm": true_lift_mm,
        "min_lift_mm": min_lift_mm,
        "end_xy_error_mm": float(official["end_xy_error_mm"]),
        "final_z_error_mm": final_z_err_mm,
        "lift_physical": lift_phys,
        "target_xy": bool(g["target_xy"]),
        "target_z_and_orientation": bool(g["target_z_and_orientation"]),
        "supported_release": bool(g["supported_release"]),
        "stable": bool(g["stable"]),
        "contact_limits": bool(g["contact_limits"]),
        "no_solver_warning": bool(g["no_solver_warning"]),
        "peak_penetration_mm": official["peak_penetration_mm"],
        "physical_pass": phys_pass,
    }


def _load_pose(case: str, registration: Path | None, meta: dict[str, Any]) -> dict[str, Any]:
    if case != "train_131_000":
        plan_path = registration.resolve() if registration is not None else ev.DEVELOPMENT
        reg = ev.read_json(plan_path)
        assert reg["source_sha256"] == ev.sha(ev.REFERENCE / "source.json")
        return reg["cases"][case]
    return {"offset_xy_mm": eight_step.CASES[case], "yaw_deg": 0.0}


def run_job_sim(
    job: Full8Job,
    job_dir: Path,
    actor: Any,
    phases_all: np.ndarray,
    steps_all: np.ndarray,
    *,
    registration: Path | None,
    max_slots: int | None = None,
) -> dict[str, Any]:
    """Execute one continuous or isolated-pair MuJoCo rollout and return structured result."""
    job_dir.mkdir(parents=True, exist_ok=True)
    meta = ev.read_json(ev.REFERENCE / "source.json")
    stages = meta["stages"]
    boundaries = np.array([s["end_s"] for s in stages], dtype=np.float64)
    with np.load(ev.REFERENCE / "commands.npz", allow_pickle=False) as stream:
        ends, dt_grid, phase_grid, plan = (
            stream["end_s"],
            stream["dt_s"],
            stream["phase"],
            stream["request"],
        )
    grid = np.arange(int(np.ceil(ends[-1] / ev.PERIOD)) + 1) * ev.PERIOD
    dense_at_end = np.searchsorted(ends, grid[1:] - ev.EPS).clip(0, len(ends) - 1)
    dense_at_start = np.searchsorted(ends, grid[:-1] + ev.EPS).clip(0, len(ends) - 1)
    reference = plan[dense_at_end].copy().astype(np.float32)
    dt = np.minimum(dt_grid[dense_at_end], dt_grid[dense_at_start])
    stage_index = np.searchsorted(boundaries, grid[:-1] + ev.EPS).clip(0, 3)

    start_pair_idx = job.start_pair - 1
    end_pair_idx = job.end_pair - 1
    start_slot = int(np.searchsorted(stage_index, start_pair_idx, side="left")) if job.mode == "isolated" else 0
    end_slot = int(np.searchsorted(stage_index, end_pair_idx, side="right"))  # exclusive of final grid index
    if max_slots is not None:
        end_slot = min(end_slot, start_slot + max_slots)

    # Re-slice live actor clocks so query_idx=0 aligns to start_slot
    if hasattr(actor, "phases"):
        actor.phases = phases_all[start_slot:]
        actor.steps = steps_all[start_slot:]

    m = ev.mujoco.MjModel.from_xml_path(meta["scene"])
    d = ev.mujoco.MjData(m)
    with np.load(ev.REFERENCE / "initial.npz", allow_pickle=False) as init:
        for k in init.files:
            if k != "time":
                getattr(d, k)[:] = init[k]
        d.time = float(init["time"])

    pose = _load_pose(job.case, registration, meta)
    eight_step.apply_registered_reset(m, d, pose)
    ev.mujoco.mj_forward(m, d)
    servo = eight_step.Servo(m, d, False)
    retargets = {}
    if job.mode == "isolated":
        retargets[3] = AssemblyGrasp(m, stages[3])
        if job.case not in {"train_131_000", "train_131_001"}:
            retargets[2] = AssemblyGrasp(m, stages[2])

    official_records: list[dict[str, Any]] = []
    physical_records: list[dict[str, Any]] = []
    tiles: list[tuple[str, Image.Image]] = []
    captured_tags: set[str] = set()
    first_runtime_error: str | None = None
    failure_loc: list[Any] | None = None
    t0 = time.monotonic()

    config = None
    stage_j = -1
    stage: dict[str, Any] = stages[0]
    obj = 0
    supports: set[int] = set()
    limits = np.zeros(3)
    peaks = np.zeros(3)
    stats: list[dict[str, Any]] = []
    peak = -float("inf")
    true_peak_z = -float("inf")
    stage_initial_z = 0.0
    ref: dict[str, Any] = {}
    max_trans = max_rot = 0.0
    cseen = cgood = 0
    predicted = np.zeros((8, 10), dtype=np.float32)

    with (
        closing(ev.Renderer(m)) as wrist_ren,
        closing(ev.Renderer(m, camera=None, width=WIDTH, height=HEIGHT)) as base_ren,
    ):
        def maybe_tile(tag: str, label: str) -> None:
            if tag not in captured_tags:
                captured_tags.add(tag)
                tiles.append((label, _capture_tile(base_ren, wrist_ren, d)))

        ph = str(phases_all[0])
        try:
            for i in range(0, end_slot):
                t = grid[i]
                j = int(stage_index[min(i, len(stage_index) - 1)])
                ph = str(phases_all[min(i, len(phases_all) - 1)])

                if config is None or j != stage_j:
                    if config is not None and stats and (job.mode == "continuous" or stage_j >= start_pair_idx):
                        maybe_tile(f"p{stage_j + 1}_end", f"p{stage_j + 1} end|{d.time:.1f}s")
                        off = eight_step.grade(m, d, stage, stats, peak, peaks, ref, (max_trans, max_rot, cseen, cgood))
                        phys = _build_physical_grade(off, stage, stage_initial_z, true_peak_z)
                        official_records.append(off)
                        physical_records.append(phys)
                        LOGGER.info(
                            "%s pair %d done: phys=%s lift=%.1f/%.1fmm xy=%.1fmm rel=%s stab=%s",
                            job.subdir,
                            stage_j + 1,
                            phys["physical_pass"],
                            phys["true_max_lift_mm"],
                            phys["min_lift_mm"],
                            phys["end_xy_error_mm"],
                            phys["supported_release"],
                            phys["stable"],
                        )
                    stage_j = j
                    stage = stages[j]
                    config = stage["config"]
                    obj = m.body(config["object_body"]).id
                    supports = {m.body(name).id for name in config["support_bodies"]}
                    limits = np.array([config["contact_limits_m"][k] for k in eight_step.CONTACT_TYPES])
                    peaks = np.zeros(3)
                    stats = []
                    peak = -float("inf")
                    stage_initial_z = float(d.xpos[obj, 2])
                    true_peak_z = stage_initial_z
                    ref = {"z": stage_initial_z, "translation": None, "rotation": None}
                    max_trans = max_rot = 0.0
                    cseen = cgood = 0
                    if job.mode == "continuous" or j >= start_pair_idx:
                        maybe_tile(f"p{j + 1}_start", f"p{j + 1} start|{d.time:.1f}s")

                support, touch, force = eight_step.contact_observation(
                    m, d, obj, supports, servo.fingers, servo.hands
                )
                vel = np.empty(6)
                ev.mujoco.mj_objectVelocity(m, d, ev.mujoco.mjtObj.mjOBJ_BODY, obj, vel, 0)
                stat = {
                    "t": float(d.time),
                    "xyz": d.xpos[obj].copy(),
                    "quat": d.xquat[obj].copy(),
                    "supports": support,
                    "touch": touch,
                    "vel": vel,
                    "forces": force,
                }
                if ph == "pick_close_force":
                    ref["z"] = float(stat["xyz"][2])
                if ph in eight_step.CARRY:
                    hand = d.body("hand_base_link")
                    local = hand.xmat.reshape(3, 3).T @ (stat["xyz"] - hand.xpos)
                    rel = np.zeros(4)
                    conj = np.empty(4)
                    ev.mujoco.mju_negQuat(conj, hand.xquat)
                    ev.mujoco.mju_mulQuat(rel, conj, stat["quat"])
                    if ref["translation"] is None:
                        ref.update(translation=local, rotation=rel)
                    cseen += 1
                    cgood += int(np.all(force > 0.01))
                    max_trans = max(max_trans, float(np.linalg.norm(local - ref["translation"])))
                    max_rot = max(max_rot, float(eight_step.rms_rotation(rel, ref["rotation"])))
                stats.append(stat)

                if (job.mode == "continuous" or j >= start_pair_idx) and ph in {"pick_lift", "place_lower"}:
                    if i > 0 and str(phases_all[i - 1]) != ph:
                        maybe_tile(f"p{j + 1}_{ph}", f"p{j + 1} {ph}|{d.time:.1f}s")

                if i < start_slot:
                    target = reference[i].astype(np.float64)
                    if j in retargets:
                        target[:6] = retargets[j].patch(d, target[:6], ph, t)
                else:
                    local_i = i - start_slot
                    if local_i % actor.commit == 0:
                        actor.base_image = base_ren.render(d)
                        wrist_rgb = wrist_ren.render(d)
                        state_vec = observe_state(m, d).astype(np.float32)
                        predicted = actor.predict(wrist_rgb, state_vec)
                    target = predicted[local_i % actor.commit].astype(np.float64)

                lo, hi = np.sort(m.actuator_ctrlrange / eight_step.RATIO[:, None], axis=1).T
                if i >= start_slot:
                    lo[6:], hi[6:] = np.maximum(lo[6:], 0.0), np.minimum(hi[6:], 1.0)
                current = d.ctrl / eight_step.RATIO
                lo[:6] = np.maximum(lo[:6], current[:6] - config["maximum_joint_speed_rad_s"] * ev.PERIOD)
                hi[:6] = np.minimum(hi[:6], current[:6] + config["maximum_joint_speed_rad_s"] * ev.PERIOD)
                target = np.clip(target, lo, hi).astype(np.float32).astype(np.float64)
                raw_bounds = np.sort(m.actuator_ctrlrange / eight_step.RATIO[:, None], axis=1)
                target = np.clip(target, raw_bounds[:, 0], raw_bounds[:, 1])

                highest = servo.advance(target, float(dt[i]), obj, limits, peaks)
                peak = max(peak, highest)
                true_peak_z = max(true_peak_z, highest)

            # Record final pair upon clean loop completion
            if config is not None and stats and (job.mode == "continuous" or stage_j >= start_pair_idx):
                maybe_tile(f"p{stage_j + 1}_end", f"p{stage_j + 1} end|{d.time:.1f}s")
                off = eight_step.grade(m, d, stage, stats, peak, peaks, ref, (max_trans, max_rot, cseen, cgood))
                phys = _build_physical_grade(off, stage, stage_initial_z, true_peak_z)
                official_records.append(off)
                physical_records.append(phys)
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            first_runtime_error = str(exc)
            failure_loc = [stage_j + 1, ph, float(d.time)]
            maybe_tile("terminal", f"term p{stage_j + 1} {ph}|{d.time:.1f}s")
            if config is not None and stats and (job.mode == "continuous" or stage_j >= start_pair_idx):
                off = eight_step.grade(m, d, stage, stats, peak, peaks, ref, (max_trans, max_rot, cseen, cgood))
                phys = _build_physical_grade(off, stage, stage_initial_z, true_peak_z)
                official_records.append(off)
                physical_records.append(phys)

    kf_name = "keyframes_full8.png" if job.mode == "continuous" else f"keyframes_pair{job.start_pair}.png"
    _save_keyframes(tiles, job_dir / kf_name)
    result = {
        "subdir": job.subdir,
        "case": job.case,
        "mode": job.mode,
        "pairs_requested": [job.start_pair, job.end_pair],
        "start_slot": start_slot,
        "end_slot": end_slot,
        "wall_s": round(time.monotonic() - t0, 2),
        "sim_end_s": float(d.time),
        "first_runtime_error": first_runtime_error,
        "failure_location": failure_loc,
        "keyframes": kf_name,
        "physical_pairs": physical_records,
        "official_stage_checks": official_records,
        "physical_pairs_passed": sum(1 for p in physical_records if p["physical_pass"]),
        "physical_pairs_total": len(physical_records),
    }
    (job_dir / "RESULT.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result


def _gpu_worker(gpu: str, jobs: list[Full8Job], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s [GPU {gpu}] %(levelname)s %(message)s")
    out_root = Path(cfg["output_root"])
    reg = Path(cfg["registration"]) if cfg["registration"] else None
    phases, _slots, boundaries = ev._phase_clock()
    steps = base_eval._step_clock(phases, boundaries)
    results: list[dict[str, Any]] = []
    proc = None
    receipt: dict[str, Any] | None = None
    log_path = out_root / f"actor_gpu{gpu}_{cfg['weights']}.log"
    try:
        with log_path.open("ab") as log_stream:
            for job in jobs:
                job_dir = out_root / job.subdir
                if cfg["overwrite"] and job_dir.exists():
                    shutil.rmtree(job_dir)
                try:
                    if cfg["local_dummy"]:
                        actor: Any = DummyActor(commit=cfg["commit"])
                    else:
                        if proc is None:
                            proc, receipt = v2_eval.open_persistent_actor_process(
                                host=cfg["host"],
                                cuda_visible_device=gpu,
                                weights=cfg["weights"],
                                actor_device="cuda:0",
                                noise_avg=cfg["noise_avg"],
                                base_seed=cfg["base_seed"],
                                drop_base_cam=False,
                                export=cfg["export"],
                                log=log_stream,
                                actor_timeout=cfg["actor_timeout"],
                                dummy=False,
                            )
                        else:
                            receipt = v2_eval.reset_persistent_actor(
                                proc,
                                drop_base_cam=False,
                                base_seed=cfg["base_seed"],
                                noise_avg=cfg["noise_avg"],
                                timeout_s=cfg["actor_timeout"],
                            )
                        assert receipt is not None
                        actor = base_eval.ActorClient(
                            proc,
                            phases,
                            cfg["actor_timeout"],
                            False,
                            commit=cfg["commit"],
                            steps=steps,
                            initial_receipt=receipt,
                        )
                    res = run_job_sim(
                        job,
                        job_dir,
                        actor,
                        phases,
                        steps,
                        registration=reg,
                        max_slots=cfg["max_slots"],
                    )
                    res["gpu"] = gpu
                    res["status"] = "ok"
                    results.append(res)
                except Exception as exc:
                    LOGGER.exception("Job %s failed", job.subdir)
                    results.append({"subdir": job.subdir, "gpu": gpu, "status": "error", "error": str(exc)})
                    if proc is not None:
                        v2_eval.close_persistent_actor_process(proc, check_returncode=False)
                        proc = None
                        receipt = None
    finally:
        if proc is not None:
            v2_eval.close_persistent_actor_process(proc, check_returncode=False)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", default="", help="Dell export dir path (unused in --local-dummy)")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--weights", choices=["raw", "ema"], default="ema")
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--noise-avg", type=int, default=4)
    parser.add_argument("--commit", type=int, default=8)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--host", default=os.environ.get("PI05_REMOTE_HOST", "gpu-server"))
    parser.add_argument("--actor-timeout", type=float, default=1200.0)
    parser.add_argument("--jobs", nargs="+", required=True)
    parser.add_argument("--local-dummy", action="store_true", help="Run pure local Mac CPU smoke test")
    parser.add_argument("--max-slots", type=int, help="Optional cap on policy slots for quick smoke test")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.local_dummy and not args.export:
        parser.error("--export is required unless --local-dummy is set")
    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    jobs = [parse_job_spec(spec) for spec in args.jobs]
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if args.local_dummy:
        gpus = ["cpu0"]
    buckets: dict[str, list[Full8Job]] = {g: [] for g in gpus}
    for idx, job in enumerate(jobs):
        buckets[gpus[idx % len(gpus)]].append(job)

    cfg = {
        "export": args.export,
        "output_root": str(out_root),
        "weights": args.weights,
        "registration": str(args.registration.resolve()) if args.registration else None,
        "noise_avg": args.noise_avg,
        "commit": args.commit,
        "base_seed": args.base_seed,
        "host": args.host,
        "actor_timeout": args.actor_timeout,
        "local_dummy": args.local_dummy,
        "max_slots": args.max_slots,
        "overwrite": args.overwrite,
    }
    t0 = time.monotonic()
    all_results: list[dict[str, Any]] = []
    if args.local_dummy:
        all_results = _gpu_worker("cpu0", jobs, cfg)
    else:
        active = [(g, b) for g, b in buckets.items() if b]
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=len(active), mp_context=ctx) as pool:
            futs = [pool.submit(_gpu_worker, g, b, cfg) for g, b in active]
            for fut in futs:
                all_results.extend(fut.result())

    summary = {
        "schema": "pi05-stage2-full8-physical-v1",
        "export": args.export or "local_dummy",
        "weights": args.weights,
        "total_jobs": len(all_results),
        "wall_s": round(time.monotonic() - t0, 2),
        "results": all_results,
    }
    (out_root / "FULL8_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    LOGGER.info("Finished %d full8 jobs in %.1fs -> %s", len(all_results), summary["wall_s"], out_root / "FULL8_SUMMARY.json")


if __name__ == "__main__":
    main()

"""Resume MuJoCo simulation from Pair 2 end (row 3985) with faster Pair 3-4 trajectories and early release."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import closing
import hashlib
import json
import os
import logging
from pathlib import Path
import shlex
import subprocess
import sys
import time
import zlib

ROOT = Path(os.environ.get("PI05_TRACK3_ROOT", str(Path(__file__).resolve().parents[2])))
DELL = Path(os.environ.get("PI05_REMOTE_TRACK3_ROOT", "./workspace/track3"))
DELL_PYTHON = os.environ.get("PI05_REMOTE_PYTHON", "python3")
TEACHER = Path(os.environ.get("PI05_TEACHER_ROOT", str(Path(__file__).resolve().parents[2] / "third_party/teacher-batch")))
RUNTIME = Path(os.environ.get("PI05_RUNTIME_ROOT", str(Path(__file__).resolve().parents[2] / "third_party/mac-runtime")))
DATA_FULL80 = ROOT / "data_full80"
WORK_DIR = ROOT / "data_fast_p34_work"
HEIGHT, WIDTH = 144, 192
BREAKPOINT_ROW = 3985

sys.dont_write_bytecode = True
if sys.platform == "darwin":
    sys.path[:0] = [str(RUNTIME), str(TEACHER / "src"), str(TEACHER.parent / "action-expert/src")]

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

LOGGER = logging.getLogger(__name__)


def _parse_hand(raw: str) -> tuple[float, float, float]:
    vals = tuple(float(x.strip()) for x in raw.split(","))
    if len(vals) != 3 or any(not np.isfinite(v) or v < 0.0 or v > 1.0 for v in vals):
        raise ValueError(f"Expected 3 hand flexion channels in [0, 1], got {raw!r}")
    return vals  # type: ignore[return-value]


def _smooth_trapezoid(
    tau: np.ndarray,
    ramp_in: float = 0.08,
    ramp_out: float = 0.08,
    floor_in: float = 0.0,
    floor_out: float = 0.0,
) -> np.ndarray:
    """Return C1 ease-in/ease-out progress mapping in [0, 1] with optional nonzero endpoint slopes."""
    if ramp_in < 0.0 or ramp_out < 0.0 or (ramp_in + ramp_out) >= 1.0:
        raise ValueError(f"Invalid ramp fractions: ramp_in={ramp_in}, ramp_out={ramp_out}")
    if not (0.0 <= floor_in <= 1.0 and 0.0 <= floor_out <= 1.0):
        raise ValueError(f"Invalid floor speeds: floor_in={floor_in}, floor_out={floor_out}")
    area = 1.0 - 0.5 * ramp_in * (1.0 - floor_in) - 0.5 * ramp_out * (1.0 - floor_out)
    out = np.empty_like(tau, dtype=np.float64)
    left = tau <= ramp_in
    right = tau >= (1.0 - ramp_out)
    mid = (~left) & (~right)
    if ramp_in > 0.0:
        tl = tau[left]
        out[left] = (
            floor_in * tl
            + 0.5 * (1.0 - floor_in) * (tl - (ramp_in / np.pi) * np.sin(np.pi * tl / ramp_in))
        ) / area
    else:
        out[left] = 0.0
    out[mid] = (tau[mid] - 0.5 * ramp_in * (1.0 - floor_in)) / area
    if ramp_out > 0.0:
        u = 1.0 - tau[right]
        tail = (
            floor_out * u
            + 0.5 * (1.0 - floor_out) * (u - (ramp_out / np.pi) * np.sin(np.pi * u / ramp_out))
        )
        out[right] = (area - tail) / area
    else:
        out[right] = 1.0
    return np.clip(out, 0.0, 1.0)


def arc_length_resample(
    prev_end: np.ndarray,
    seg: np.ndarray,
    target_n: int,
    max_joint_speed_rad_s: float = 0.35,
    period_s: float = 0.04,
    *,
    ramp_in: float = 0.08,
    ramp_out: float = 0.08,
    floor_in: float = 0.0,
    floor_out: float = 0.0,
) -> np.ndarray:
    """Resample a control segment along 6-DOF arc length with C1 ease-in/out endpoints."""
    if target_n < 2:
        raise ValueError(f"target_n must be >= 2, got {target_n}")
    pts = np.vstack([prev_end[None, :].astype(np.float64), seg.astype(np.float64)])
    ds = np.linalg.norm(np.diff(pts[:, :6], axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(ds)])
    total = float(cum[-1])
    tau = np.linspace(1.0 / target_n, 1.0, target_n, dtype=np.float64)
    prog = _smooth_trapezoid(
        tau, ramp_in=ramp_in, ramp_out=ramp_out, floor_in=floor_in, floor_out=floor_out,
    )
    if total <= 1e-12:
        s_grid = np.linspace(0.0, 1.0, len(pts), dtype=np.float64)
        q = prog
    else:
        s_grid = cum
        q = prog * total
    out = np.column_stack([np.interp(q, s_grid, pts[:, d]) for d in range(pts.shape[1])]).astype(np.float64)
    out[-1] = seg[-1].astype(np.float64)
    out[:, 9] = 0.0
    step_max = float(np.abs(np.diff(np.vstack([prev_end[None, :6], out[:, :6]]), axis=0)).max())
    limit = max_joint_speed_rad_s * period_s
    if step_max >= limit:
        raise ValueError(f"Resampled joint step {step_max:.5f} rad exceeds limit {limit:.5f} rad (target_n={target_n})")
    return out


def _contiguous_runs(phases: np.ndarray, pairs: np.ndarray, target_pair: int) -> list[tuple[str, int, int]]:
    idx = np.flatnonzero(pairs == target_pair)
    runs: list[tuple[str, int, int]] = []
    start = int(idx[0])
    end_lim = int(idx[-1]) + 1
    for k in range(start + 1, end_lim + 1):
        if k == end_lim or str(phases[k]) != str(phases[start]):
            runs.append((str(phases[start]), start, k))
            start = k
    return runs


def build_p34_schedule(
    source_dir: Path,
    *,
    p3_transport_frames: int,
    p3_approach_frames: int,
    p3_lower_frames: int,
    p4_transport_frames: int,
    p4_approach_frames: int,
    p3_release_hand: tuple[float, float, float],
    p4_release_hand: tuple[float, float, float],
) -> dict[str, np.ndarray]:
    """Build deterministic 25 Hz Pair 3-4 controls/phases/dt schedule from frozen reference_131."""
    from common import EPS, PERIOD

    meta = json.loads((source_dir / "source.json").read_text())
    boundaries = np.array([s["end_s"] for s in meta["stages"]], dtype=np.float64)
    max_speed_p3 = float(meta["stages"][2]["config"]["maximum_joint_speed_rad_s"])
    max_speed_p4 = float(meta["stages"][3]["config"]["maximum_joint_speed_rad_s"])

    with np.load(source_dir / "commands.npz", allow_pickle=False) as stream:
        ends = stream["end_s"]
        dt_grid = stream["dt_s"]
        phase_grid = stream["phase"]
        req = stream["request"]

    grid = np.arange(int(np.ceil(ends[-1] / PERIOD)) + 1) * PERIOD
    de = np.searchsorted(ends, grid[1:] - EPS).clip(0, len(ends) - 1)
    ds = np.searchsorted(ends, grid[:-1] + EPS).clip(0, len(ends) - 1)
    ref = req[de].astype(np.float64)
    ph = np.asarray([str(x) for x in phase_grid[ds]])
    dt = np.minimum(dt_grid[de], dt_grid[ds]).astype(np.float64)
    sj = np.searchsorted(boundaries, grid[:-1] + EPS).clip(0, 3)

    if int(sj[BREAKPOINT_ROW - 1]) != 1 or int(sj[BREAKPOINT_ROW]) != 2:
        raise ValueError("Unexpected Pair 2/3 boundary row in reference schedule")

    ctrls: list[np.ndarray] = []
    out_phases: list[np.ndarray] = []
    out_pairs: list[np.ndarray] = []
    out_dts: list[np.ndarray] = []

    def append_seg(c: np.ndarray, phase_name: str, pair_idx: int, seg_dt: np.ndarray | float) -> None:
        n = len(c)
        ctrls.append(c.astype(np.float64))
        out_phases.append(np.full(n, phase_name, dtype=object))
        out_pairs.append(np.full(n, pair_idx, dtype=np.int64))
        if np.ndim(seg_dt) == 0:
            out_dts.append(np.full(n, float(seg_dt), dtype=np.float64))
        else:
            arr = np.asarray(seg_dt, dtype=np.float64)
            if len(arr) != n:
                raise ValueError(f"dt len mismatch for {phase_name}: {len(arr)} vs {n}")
            out_dts.append(arr)

    def make_hand_ramp(arm_hold: np.ndarray, h_start: np.ndarray, h_end: tuple[float, float, float], n: int) -> np.ndarray:
        seg = np.tile(np.r_[arm_hold[:6], 0.0, 0.0, 0.0, 0.0], (n, 1)).astype(np.float64)
        target_h = np.asarray(h_end, dtype=np.float64)
        for i in range(n):
            alpha = float(i + 1) / float(n)
            seg[i, 6:9] = (1.0 - alpha) * h_start[:3] + alpha * target_h
        return seg

    prev_end = ref[BREAKPOINT_ROW - 1].copy()

    for pair_idx, t_frames, a_frames, l_frames, rel_hand, max_spd in (
        (2, p3_transport_frames, p3_approach_frames, p3_lower_frames, p3_release_hand, max_speed_p3),
        (3, p4_transport_frames, p4_approach_frames, None, p4_release_hand, max_speed_p4),
    ):
        runs = _contiguous_runs(ph, sj, pair_idx)
        for name, a, b in runs:
            seg = ref[a:b]
            seg_dt = dt[a:b]
            if name == "object_settle":
                c = np.tile(seg[-1], (38, 1))
                append_seg(c, name, pair_idx, float(seg_dt[0]))
            elif name in {"pick_open_source", "pick_preshape"}:
                c = np.tile(seg[-1], (12, 1))
                append_seg(c, name, pair_idx, float(seg_dt[0]))
            elif name == "transport":
                c = arc_length_resample(prev_end, seg, t_frames, max_joint_speed_rad_s=max_spd, period_s=PERIOD)
                append_seg(c, name, pair_idx, 0.002)
            elif name == "place_approach" and a_frames is not None:
                if pair_idx == 2:
                    c = arc_length_resample(
                        prev_end, seg, a_frames, max_joint_speed_rad_s=max_spd, period_s=PERIOD,
                        ramp_in=0.08, ramp_out=0.15, floor_in=0.0, floor_out=0.40,
                    )
                else:
                    c = arc_length_resample(prev_end, seg, a_frames, max_joint_speed_rad_s=max_spd, period_s=PERIOD)
                append_seg(c, name, pair_idx, 0.002)
            elif name == "place_lower" and l_frames is not None:
                c = arc_length_resample(
                    prev_end, seg, l_frames, max_joint_speed_rad_s=max_spd, period_s=PERIOD,
                    ramp_in=0.15, ramp_out=0.12, floor_in=0.40, floor_out=0.0,
                )
                pl_dt = np.full(l_frames, 0.002, dtype=np.float64)
                pl_dt[-1] = float(seg_dt[-1])
                append_seg(c, name, pair_idx, pl_dt)
            elif name == "release":
                c = make_hand_ramp(prev_end[:6], prev_end[6:9], rel_hand, len(seg))
                append_seg(c, name, pair_idx, float(seg_dt[0]))
            elif name == "place_clear":
                c = seg.copy()
                c[:, 6:9] = np.asarray(rel_hand, dtype=np.float64)
                c[:, 9] = 0.0
                append_seg(c, name, pair_idx, float(seg_dt[0]))
            elif name == "place_open_clear":
                if max(rel_hand) <= 1e-6:
                    c = np.tile(np.r_[prev_end[:6], 0.0, 0.0, 0.0, 0.0], (12, 1))
                else:
                    c = make_hand_ramp(prev_end[:6], prev_end[6:9], (0.0, 0.0, 0.0), 24)
                append_seg(c, name, pair_idx, float(seg_dt[0]))
            elif name == "final_settle":
                c = np.tile(seg[-1], (50, 1))
                append_seg(c, name, pair_idx, float(seg_dt[0]))
            else:
                append_seg(seg.copy(), name, pair_idx, seg_dt)
            prev_end = ctrls[-1][-1].copy()

    return {
        "controls": np.concatenate(ctrls, axis=0),
        "phase": np.concatenate(out_phases, axis=0).astype("<U16"),
        "pair": np.concatenate(out_pairs, axis=0),
        "dt": np.concatenate(out_dts, axis=0),
    }


def _array_sha(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    mv = memoryview(np.ascontiguousarray(arr)).cast("B")
    step = 16 << 20
    for off in range(0, len(mv), step):
        h.update(mv[off:off + step])
    return h.hexdigest()


def _delta_compress_rgb(arr: np.ndarray) -> tuple[str, bytes]:
    val_sha = _array_sha(arr)
    delta = np.empty_like(arr)
    delta[0] = arr[0]
    delta[1:] = arr[1:] - arr[:-1]
    blob = zlib.compress(delta.tobytes(), level=6)
    return val_sha, blob


def _save_smoke_keyframes(
    out_path: Path,
    wrist_rgb: np.ndarray,
    base_rgb: np.ndarray,
    phases: np.ndarray,
    pairs: np.ndarray,
    times: np.ndarray,
) -> None:
    tiles: list[tuple[str, Image.Image]] = []
    for p in (2, 3):
        p_idx = np.flatnonzero(pairs == p)
        seen: list[tuple[int, str]] = []
        last_ph = ""
        for idx in p_idx:
            ph = str(phases[idx])
            if ph != last_ph:
                seen.append((int(idx), ph))
                last_ph = ph
        seen.append((int(p_idx[-1]), f"{phases[p_idx[-1]]}_end"))
        for idx, tag in seen:
            if tag in {"pick_open_source", "pick_preshape", "pick_pregrasp"}:
                continue
            combo = np.vstack([base_rgb[idx], wrist_rgb[idx]])
            tiles.append((f"P{p+1} {tag} {times[idx]:.1f}s", Image.fromarray(combo)))
    cols = 5
    rows_n = (len(tiles) + cols - 1) // cols
    tw, th = WIDTH + 12, HEIGHT * 2 + 24
    canvas = Image.new("RGB", (cols * tw, rows_n * th), (240, 242, 245))
    draw = ImageDraw.Draw(canvas)
    for k, (lbl, im) in enumerate(tiles):
        r, c = divmod(k, cols)
        x0, y0 = c * tw + 6, r * th + 18
        canvas.paste(im, (x0, y0))
        draw.text((x0, y0 - 15), lbl, fill=(20, 20, 20))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def simulate_p34_episode(
    episode: str,
    ep_info: dict[str, object],
    source_meta: dict[str, object],
    schedule: dict[str, np.ndarray],
    *,
    save_smoke_dir: Path | None = None,
) -> dict[str, object]:
    """Resume MuJoCo at row 3985, verify gates for Pair 3 and Pair 4, and render dual cameras."""
    import mujoco
    from common import CAMERA, EPS, PERIOD, STATE_FIELDS, observe_state
    from eight_step import CARRY, CONTACT_TYPES, RATIO, Servo, contact_observation, grade, rms_rotation
    from render import Renderer
    from retarget import AssemblyGrasp

    t0 = time.monotonic()
    al_path = Path(str(ep_info["aligned_states"]))
    dn_path = Path(str(ep_info["data_npz"]))
    stages = source_meta["stages"]  # type: ignore[index]

    with np.load(al_path, allow_pickle=False) as al:
        if int(al["pair"][BREAKPOINT_ROW]) != 3 or str(al["phase"][BREAKPOINT_ROW]) != "object_settle":
            raise ValueError(f"{episode}: row {BREAKPOINT_ROW} boundary mismatch")
        t_start = float(al["time_s"][BREAKPOINT_ROW])
        dt_start = float(al["dt_s"][BREAKPOINT_ROW])
        ref_state = np.asarray(al["state"][BREAKPOINT_ROW], dtype=np.float32)
        init_fields = {k: np.asarray(al[k][BREAKPOINT_ROW]).copy() for k in STATE_FIELDS}

    with np.load(dn_path, allow_pickle=False) as sealed:
        sealed_wrist_row = np.asarray(sealed["rgb"][BREAKPOINT_ROW], dtype=np.uint8)
        sealed_state_row = np.asarray(sealed["state"][BREAKPOINT_ROW], dtype=np.float32)

    m = mujoco.MjModel.from_xml_path(str(source_meta["scene"]))
    d = mujoco.MjData(m)
    for k in STATE_FIELDS:
        getattr(d, k)[:] = init_fields[k]
    d.time = t_start
    m.opt.timestep = dt_start
    mujoco.mj_forward(m, d)

    state_diff = float(np.max(np.abs(observe_state(m, d).astype(np.float32) - ref_state)))
    sealed_state_diff = float(np.max(np.abs(ref_state - sealed_state_row)))
    if state_diff >= 1e-5 or sealed_state_diff >= 1e-5:
        raise ValueError(f"{episode}: breakpoint state diff too large: {state_diff} / {sealed_state_diff}")

    servo = Servo(m, d, no_skip=False)
    retargets = {
        2: AssemblyGrasp(m, stages[2]),
        3: AssemblyGrasp(m, stages[3]),
    }

    controls = schedule["controls"]
    phases = schedule["phase"]
    pairs = schedule["pair"]
    dts = schedule["dt"]
    n_ctrl = len(controls)
    n_rows = n_ctrl + 1

    out_states = np.empty((n_rows, 20), dtype=np.float32)
    out_times = np.empty((n_rows,), dtype=np.float64)
    out_phases = np.empty((n_rows,), dtype=object)
    out_pairs = np.empty((n_rows,), dtype=np.int64)
    out_actions = np.empty((n_ctrl, 10), dtype=np.float32)
    wrist_rgb = np.empty((n_rows, HEIGHT, WIDTH, 3), dtype=np.uint8)
    base_rgb = np.empty((n_rows, HEIGHT, WIDTH, 3), dtype=np.uint8)

    stage_j = -1
    config = None
    obj = -1
    supports: set[int] = set()
    limits = np.zeros(3, dtype=np.float64)
    peaks = np.zeros(3, dtype=np.float64)
    stats: list[dict] = []
    peak = -float("inf")
    ref = {"z": 0.0, "translation": None, "rotation": None}
    max_trans = 0.0
    max_rot = 0.0
    cseen = 0
    cgood = 0
    records: list[dict] = []
    first_failure = None

    raw_bounds = np.sort(m.actuator_ctrlrange / RATIO[:, None], axis=1)

    with closing(Renderer(m, camera=CAMERA, width=WIDTH, height=HEIGHT)) as wrist_ren, \
            closing(Renderer(m, camera=None, width=WIDTH, height=HEIGHT)) as base_ren:
        try:
            for i in range(n_rows):
                t_expected = t_start + i * PERIOD
                if abs(float(d.time) - t_expected) > 5e-7:
                    raise RuntimeError(f"physics and control clocks diverged at local row {i}: {d.time} vs {t_expected}")
                k = min(i, n_ctrl - 1)
                j = int(pairs[k])
                ph = str(phases[k])
                if config is None or j != stage_j:
                    if config is not None:
                        rep = grade(m, d, stages[stage_j], stats, peak, peaks, ref, (max_trans, max_rot, cseen, cgood))
                        records.append(rep)
                        if not rep["success"]:
                            first_failure = "pair_gate:" + ",".join(gk for gk, gv in rep["gates"].items() if not gv)
                            break
                    stage_j = j
                    stage = stages[j]
                    config = stage["config"]
                    obj = m.body(config["object_body"]).id
                    supports = {m.body(name).id for name in config["support_bodies"]}
                    limits = np.array([config["contact_limits_m"][ct_name] for ct_name in CONTACT_TYPES])
                    peaks = np.zeros(3, dtype=np.float64)
                    stats = []
                    peak = -float("inf")
                    ref = {"z": float(d.xpos[obj, 2]), "translation": None, "rotation": None}
                    max_trans = 0.0
                    max_rot = 0.0
                    cseen = 0
                    cgood = 0

                support, touch, force = contact_observation(m, d, obj, supports, servo.fingers, servo.hands)
                vel = np.empty(6)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, obj, vel, 0)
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
                if ph in CARRY:
                    hand = d.body("hand_base_link")
                    local = hand.xmat.reshape(3, 3).T @ (stat["xyz"] - hand.xpos)
                    rel = np.zeros(4)
                    conj = np.empty(4)
                    mujoco.mju_negQuat(conj, hand.xquat)
                    mujoco.mju_mulQuat(rel, conj, stat["quat"])
                    if ref["translation"] is None:
                        ref.update(translation=local, rotation=rel)
                    cseen += 1
                    cgood += int(np.all(force > 0.01))
                    max_trans = max(max_trans, float(np.linalg.norm(local - ref["translation"])))
                    max_rot = max(max_rot, float(rms_rotation(rel, ref["rotation"])))
                stats.append(stat)

                out_times[i] = float(d.time)
                out_states[i] = observe_state(m, d).astype(np.float32)
                out_phases[i] = ph
                out_pairs[i] = j
                wrist_rgb[i] = wrist_ren.render(d)
                base_rgb[i] = base_ren.render(d)
                if i == 0:
                    px_diff = int(np.abs(wrist_rgb[0].astype(np.int16) - sealed_wrist_row).max())
                    if px_diff != 0:
                        raise RuntimeError(f"{episode}: row {BREAKPOINT_ROW} wrist pixel diff={px_diff}")

                if i == n_rows - 1:
                    rep = grade(m, d, stages[stage_j], stats, peak, peaks, ref, (max_trans, max_rot, cseen, cgood))
                    records.append(rep)
                    if not rep["success"]:
                        first_failure = "pair_gate:" + ",".join(gk for gk, gv in rep["gates"].items() if not gv)
                    break

                target = controls[i].copy()
                if j in retargets:
                    target[:6] = retargets[j].patch(d, target[:6], ph, float(d.time))
                lo, hi = np.sort(m.actuator_ctrlrange / RATIO[:, None], axis=1).T
                current = d.ctrl / RATIO
                lo[:6] = np.maximum(lo[:6], current[:6] - config["maximum_joint_speed_rad_s"] * PERIOD)
                hi[:6] = np.minimum(hi[:6], current[:6] + config["maximum_joint_speed_rad_s"] * PERIOD)
                target = np.clip(target, lo, hi).astype(np.float32).astype(np.float64)
                target = np.clip(target, raw_bounds[:, 0], raw_bounds[:, 1])
                highest = servo.advance(target, float(dts[i]), obj, limits, peaks)
                peak = max(peak, highest)
                out_actions[i] = target.astype(np.float32)
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            first_failure = str(exc)

    accepted = len(records) == 2 and all(r["success"] for r in records) and first_failure is None
    if not accepted:
        raise RuntimeError(f"{episode} fast_p34 simulation failed: first_failure={first_failure}, records={records}")

    out_phases_u16 = out_phases.astype("<U16")
    out_source_steps = np.array(
        [2 * (int(pr) + 1) - int(str(ph).startswith(("object_settle", "pick_"))) for pr, ph in zip(out_pairs, out_phases_u16)],
        dtype=np.int64,
    )
    if not (np.array_equal(np.unique(out_source_steps), np.array([5, 6, 7, 8])) and np.all(np.diff(out_source_steps) >= 0)):
        raise ValueError(f"{episode}: invalid source_steps sequence")

    if save_smoke_dir is not None:
        save_smoke_dir.mkdir(parents=True, exist_ok=True)
        _save_smoke_keyframes(
            save_smoke_dir / f"{episode}_keyframes.png",
            wrist_rgb, base_rgb, out_phases_u16, out_pairs, out_times,
        )
        (save_smoke_dir / f"{episode}_grade.json").write_text(
            json.dumps({"episode": episode, "rows_p34": n_rows, "records": records, "elapsed_s": time.monotonic() - t0}, indent=2) + "\n"
        )

    wrist_sha, wrist_blob = _delta_compress_rgb(wrist_rgb)
    base_sha, base_blob = _delta_compress_rgb(base_rgb)

    import io
    buf = io.BytesIO()
    np.savez(
        buf,
        time_s=out_times,
        state=out_states,
        endpoint=out_actions,
        phase=out_phases_u16,
        source_step=out_source_steps,
    )
    npz_bytes = buf.getvalue()
    meta = {
        "episode": episode,
        "breakpoint_row": BREAKPOINT_ROW,
        "rows_p34": n_rows,
        "state_sha256": _array_sha(out_states),
        "endpoint_sha256": _array_sha(out_actions),
        "wrist_values_sha256": wrist_sha,
        "base_values_sha256": base_sha,
        "records": records,
    }
    return {
        "episode": episode,
        "rows_p34": n_rows,
        "meta_json": json.dumps(meta, separators=(",", ":"), allow_nan=False).encode("utf-8"),
        "npz_bytes": npz_bytes,
        "wrist_blob": wrist_blob,
        "base_blob": base_blob,
        "sim_s": time.monotonic() - t0,
        "records": records,
    }


def _pack_wire_payload(res: dict[str, object]) -> bytes:
    """Pack length-prefixed binary sections: meta_json, npz_bytes, wrist_blob, base_blob."""
    parts = [res["meta_json"], res["npz_bytes"], res["wrist_blob"], res["base_blob"]]  # type: ignore[list-item]
    chunks = [len(p).to_bytes(8, "little") + p for p in parts]
    return b"".join(chunks)


def upload_to_dell(host: str, res: dict[str, object], out_dataset: str, out_sidecar: str) -> tuple[str, float, float]:
    t0 = time.monotonic()
    ep = str(res["episode"])
    payload = _pack_wire_payload(res)
    remote_cmd = [
        "env", "CUDA_VISIBLE_DEVICES=", f"TMPDIR={DELL}/tmp",
        DELL_PYTHON, "-B", str(DELL / "code/splice_fast_p34_on_dell.py"),
        "splice",
        "--episode", ep,
        "--out-dataset", out_dataset,
        "--out-sidecar", out_sidecar,
    ]
    proc = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, shlex.join(remote_cmd)],
        input=payload, capture_output=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Dell splice failed for {ep}: rc={proc.returncode} stderr={proc.stderr.decode(errors='replace')}")
    return ep, len(payload) / 1e6, time.monotonic() - t0


def remote_done_episodes(host: str, out_dataset: str, out_sidecar: str) -> set[str]:
    cmd = (
        f"for m in {shlex.quote(out_sidecar)}/*_full8_manifest.json; do "
        f"[ -e \"$m\" ] || continue; "
        f"ep=$(basename \"$m\" _full8_manifest.json); "
        f"[ -s {shlex.quote(out_dataset)}/\"$ep\"/data.npz ] && echo \"$ep\"; "
        f"done"
    )
    out = subprocess.check_output(["ssh", "-T", "-o", "BatchMode=yes", host, cmd], text=True)
    return {line.strip() for line in out.splitlines() if line.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", nargs="+")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--host", default=os.environ.get("PI05_REMOTE_HOST", "gpu-server"))
    parser.add_argument("--out-dataset", default=f"{DELL}/final80-v2-fast-p34")
    parser.add_argument("--out-sidecar", default=f"{DELL}/data_fast_p34_sidecar")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--uploaders", type=int, default=2)
    parser.add_argument("--p3-transport-frames", type=int, default=700)
    parser.add_argument("--p3-approach-frames", type=int, default=115)
    parser.add_argument("--p3-lower-frames", type=int, default=110)
    parser.add_argument("--p4-transport-frames", type=int, default=300)
    parser.add_argument("--p4-approach-frames", type=int, default=175)
    parser.add_argument("--p3-release-hand", default="0.0,0.0,0.0")
    parser.add_argument("--p4-release-hand", default="0.0,0.0,0.0")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    sources = json.loads((DATA_FULL80 / "episode_sources.json").read_text())
    src_dir = TEACHER / "reference_131"
    source_meta = json.loads((src_dir / "source.json").read_text())

    p3_rel = _parse_hand(args.p3_release_hand)
    p4_rel = _parse_hand(args.p4_release_hand)
    schedule = build_p34_schedule(
        src_dir,
        p3_transport_frames=args.p3_transport_frames,
        p3_approach_frames=args.p3_approach_frames,
        p3_lower_frames=args.p3_lower_frames,
        p4_transport_frames=args.p4_transport_frames,
        p4_approach_frames=args.p4_approach_frames,
        p3_release_hand=p3_rel,
        p4_release_hand=p4_rel,
    )
    LOGGER.info(
        "Built Pair 3-4 schedule: total_controls=%d (%.2fs), new total episode=%.2fs",
        len(schedule["controls"]),
        len(schedule["controls"]) * 0.04,
        159.40 + len(schedule["controls"]) * 0.04,
    )

    targets = list(args.episodes) if args.episodes else list(sources.keys())

    if args.smoke_only:
        smoke_dir = WORK_DIR / "smoke"
        with ProcessPoolExecutor(max_workers=min(args.workers, len(targets))) as pool:
            futs = {
                pool.submit(simulate_p34_episode, ep, sources[ep], source_meta, schedule, save_smoke_dir=smoke_dir): ep
                for ep in targets
            }
            for fut in as_completed(futs):
                ep = futs[fut]
                res = fut.result()
                recs = res["records"]
                LOGGER.info(
                    "SMOKE PASS %s (rows_p34=%d, sim=%.1fs): P3(lift=%.1fmm, xy=%.2fmm, env=%.2fmm) P4(lift=%.1fmm, xy=%.2fmm, env=%.2fmm)",
                    ep,
                    res["rows_p34"],
                    res["sim_s"],
                    recs[0]["max_lift_mm"],
                    recs[0]["end_xy_error_mm"],
                    recs[0]["peak_penetration_mm"]["robot_environment"],
                    recs[1]["max_lift_mm"],
                    recs[1]["end_xy_error_mm"],
                    recs[1]["peak_penetration_mm"]["robot_environment"],
                )
        return

    already = remote_done_episodes(args.host, args.out_dataset, args.out_sidecar)
    pending = [ep for ep in targets if ep not in already]
    LOGGER.info("Targets=%d, already_on_dell=%d, pending=%d", len(targets), len(already), len(pending))
    if not pending:
        return

    done_count = len(already)
    total_count = len(targets)
    with ProcessPoolExecutor(max_workers=args.workers) as sim_pool, \
            ThreadPoolExecutor(max_workers=args.uploaders) as up_pool:
        sim_futs = {
            sim_pool.submit(simulate_p34_episode, ep, sources[ep], source_meta, schedule): ep
            for ep in pending
        }
        up_futs = {}
        for sf in as_completed(sim_futs):
            ep = sim_futs[sf]
            res = sf.result()
            uf = up_pool.submit(upload_to_dell, args.host, res, args.out_dataset, args.out_sidecar)
            up_futs[uf] = (ep, res["sim_s"], res["rows_p34"])
            while len(up_futs) >= args.uploaders * 2:
                for finished in as_completed(list(up_futs.keys())):
                    u_ep, u_sim_s, u_rows = up_futs.pop(finished)
                    _, mb, up_s = finished.result()
                    done_count += 1
                    LOGGER.info(
                        "[%d/%d] %s synced (total_rows=%d, %.2f MB, sim=%.1fs, upload=%.1fs)",
                        done_count, total_count, u_ep, BREAKPOINT_ROW + int(u_rows), mb, u_sim_s, up_s,
                    )
                    break
        for finished in as_completed(list(up_futs.keys())):
            u_ep, u_sim_s, u_rows = up_futs[finished]
            _, mb, up_s = finished.result()
            done_count += 1
            LOGGER.info(
                "[%d/%d] %s synced (total_rows=%d, %.2f MB, sim=%.1fs, upload=%.1fs)",
                done_count, total_count, u_ep, BREAKPOINT_ROW + int(u_rows), mb, u_sim_s, up_s,
            )


if __name__ == "__main__":
    main()

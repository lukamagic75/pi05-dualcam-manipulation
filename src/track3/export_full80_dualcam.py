"""Render all 80 full 8-stage episodes' panoramic base_rgb on Mac and stream bit-exactly to remote GPU host."""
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
HEIGHT, WIDTH = 144, 192

sys.dont_write_bytecode = True
if sys.platform == "darwin":
    sys.path[:0] = [str(RUNTIME), str(TEACHER / "src"), str(TEACHER.parent / "action-expert/src")]

import numpy as np

LOGGER = logging.getLogger(__name__)


def array_sha(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    mv = memoryview(np.ascontiguousarray(arr)).cast("B")
    step = 16 << 20
    for offset in range(0, len(mv), step):
        h.update(mv[offset:offset + step])
    return h.hexdigest()


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def render_and_compress(episode: str, info: dict[str, object], scene_path: str, scene_sha256: str) -> dict[str, object]:
    """Verify alignment, render 12,219 panoramic frames on Mac, spot-check wrist RGB, and compress."""
    import mujoco
    from common import CAMERA, STATE_FIELDS, observe_state
    from render import Renderer

    t0 = time.monotonic()
    rows = int(info["rows"])
    al_path = Path(str(info["aligned_states"]))
    dn_path = Path(str(info["data_npz"]))
    sealed_sha = str(info["sealed_sha256"])
    if file_sha(dn_path) != sealed_sha:
        raise ValueError(f"{episode}: local data.npz SHA mismatch vs Dell sealed")

    with np.load(dn_path, allow_pickle=False) as sealed:
        s_time = np.asarray(sealed["time_s"], dtype=np.float64)
        s_state = np.asarray(sealed["state"], dtype=np.float32)
        s_rgb = np.asarray(sealed["rgb"], dtype=np.uint8)
    with np.load(al_path, allow_pickle=False) as saved:
        a_time = np.asarray(saved["time_s"], dtype=np.float64)
        a_state = np.asarray(saved["state"], dtype=np.float32)
        a_dt = np.asarray(saved["dt_s"], dtype=np.float64)
        a_pair = np.asarray(saved["pair"], dtype=np.int64)
        if not (len(s_time) == len(a_time) == rows):
            raise ValueError(f"{episode}: row count mismatch {len(s_time)} / {len(a_time)} vs {rows}")
        if not np.array_equal(a_time, s_time):
            raise ValueError(f"{episode}: time_s exact mismatch")
        if not np.array_equal(a_state, s_state):
            diff = float(np.max(np.abs(a_state - s_state)))
            if diff >= 1e-5:
                raise ValueError(f"{episode}: state mismatch {diff}")
        fields = {k: np.asarray(saved[k]) for k in STATE_FIELDS}

    # Spot-check wrist pixels on ~60 rows including row 0, pair boundaries, and final row.
    spot = set(np.linspace(0, rows - 1, 56, dtype=int).tolist())
    for p in (1, 2, 3, 4):
        idx = np.flatnonzero(a_pair == p)
        if len(idx):
            spot.add(int(idx[0]))
            spot.add(int(idx[-1]))

    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)
    base = np.empty((rows, HEIGHT, WIDTH, 3), dtype=np.uint8)
    max_state_diff = 0.0
    with closing(Renderer(model, camera=CAMERA, width=WIDTH, height=HEIGHT)) as wrist, closing(
            Renderer(model, camera=None, width=WIDTH, height=HEIGHT)) as panorama:
        for i in range(rows):
            for field in STATE_FIELDS:
                getattr(data, field)[:] = fields[field][i]
            model.opt.timestep = float(a_dt[min(i, len(a_dt) - 1)])
            data.time = float(a_time[i])
            mujoco.mj_forward(model, data)
            if i in spot:
                obs = observe_state(model, data)
                max_state_diff = max(max_state_diff, float(np.max(np.abs(obs - s_state[i]))))
                if max_state_diff >= 1e-5:
                    raise ValueError(f"{episode}: mj_forward state mismatch at {i}: {max_state_diff}")
                w_img = wrist.render(data)
                if not np.array_equal(w_img, s_rgb[i]):
                    diff = int(np.abs(w_img.astype(np.int16) - s_rgb[i]).max())
                    raise ValueError(f"{episode}: wrist pixel mismatch at row {i}, max diff {diff}")
            base[i] = panorama.render(data)

    values_sha = array_sha(base)
    delta = np.empty_like(base)
    delta[0] = base[0]
    delta[1:] = base[1:] - base[:-1]
    compressed = zlib.compress(delta.tobytes(), level=6)
    del delta, base

    meta = {
        "sealed_npz_sha256": sealed_sha,
        "aligned_states_sha256": file_sha(al_path),
        "scene_sha256": scene_sha256,
        "mujoco_version": mujoco.__version__,
        "spot_checked_wrist_rows": len(spot),
        "spot_wrist_max_intensity_diff": 0,
        "alignment": {
            "time_exact": True,
            "state_max_abs_diff": max_state_diff,
            "sealed_state_sha256": array_sha(s_state),
            "sealed_time_sha256": array_sha(s_time),
            "sealed_wrist_sha256": array_sha(s_rgb),
        },
    }
    return {
        "episode": episode,
        "rows": rows,
        "values_sha256": values_sha,
        "compressed": compressed,
        "meta_json": json.dumps(meta, separators=(",", ":"), allow_nan=False),
        "render_s": time.monotonic() - t0,
    }


def upload_to_dell(host: str, result: dict[str, object]) -> tuple[str, float, float]:
    """Stream compressed delta payload to remote GPU host decoder and return (episode, mb, upload_s)."""
    t0 = time.monotonic()
    ep = str(result["episode"])
    payload: bytes = result["compressed"]  # type: ignore[assignment]
    remote_cmd = [
        "env", "CUDA_VISIBLE_DEVICES=", f"TMPDIR={DELL}/tmp",
        DELL_PYTHON, "-B", str(DELL / "code/decode_full80_sidecar.py"),
        "--episode", ep,
        "--rows", str(result["rows"]),
        "--values-sha256", str(result["values_sha256"]),
        "--meta-json", str(result["meta_json"]),
    ]
    proc = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, shlex.join(remote_cmd)],
        input=payload, capture_output=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Dell decode failed for {ep}: rc={proc.returncode} stderr={proc.stderr.decode(errors='replace')}")
    return ep, len(payload) / 1e6, time.monotonic() - t0


def remote_done_episodes(host: str) -> set[str]:
    cmd = f"ls {DELL}/data_full80/*_full8_manifest.json 2>/dev/null | xargs -r -n1 basename | sed 's/_full8_manifest.json//'"
    out = subprocess.check_output(["ssh", "-T", "-o", "BatchMode=yes", host, cmd], text=True)
    return {line.strip() for line in out.splitlines() if line.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("PI05_REMOTE_HOST", "gpu-server"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--uploaders", type=int, default=2)
    parser.add_argument("--episodes", nargs="+")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    sources = json.loads((DATA_FULL80 / "episode_sources.json").read_text())
    source_meta = json.loads((TEACHER / "reference_131/source.json").read_text())
    scene_path = str(source_meta["scene"])
    scene_sha256 = str(source_meta["scene_sha256"])

    targets = list(args.episodes) if args.episodes else list(sources.keys())
    already = remote_done_episodes(args.host)
    pending = [ep for ep in targets if ep not in already]
    LOGGER.info("Targets=%d, already_on_dell=%d, pending=%d", len(targets), len(already), len(pending))
    if not pending:
        return

    done_count = len(already)
    total_count = len(targets)
    with ProcessPoolExecutor(max_workers=args.workers) as render_pool, \
            ThreadPoolExecutor(max_workers=args.uploaders) as upload_pool:
        render_futs = {
            render_pool.submit(render_and_compress, ep, sources[ep], scene_path, scene_sha256): ep
            for ep in pending
        }
        upload_futs = {}
        for rf in as_completed(render_futs):
            ep = render_futs[rf]
            res = rf.result()
            uf = upload_pool.submit(upload_to_dell, args.host, res)
            upload_futs[uf] = (ep, res["render_s"])
            # Drain completed uploads without unbounded memory buildup
            while len(upload_futs) >= args.uploaders * 2:
                for finished in as_completed(list(upload_futs.keys())):
                    u_ep, u_render_s = upload_futs.pop(finished)
                    _, mb, up_s = finished.result()
                    done_count += 1
                    LOGGER.info("[%d/%d] %s synced cleanly (%.2f MB, render=%.1fs, upload=%.1fs)",
                                done_count, total_count, u_ep, mb, u_render_s, up_s)
                    break
        for uf in as_completed(list(upload_futs.keys())):
            u_ep, u_render_s = upload_futs[uf]
            _, mb, up_s = uf.result()
            done_count += 1
            LOGGER.info("[%d/%d] %s synced cleanly (%.2f MB, render=%.1fs, upload=%.1fs)",
                        done_count, total_count, u_ep, mb, u_render_s, up_s)


if __name__ == "__main__":
    main()

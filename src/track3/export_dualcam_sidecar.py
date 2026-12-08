"""Replay the accepted codec-aligned teacher and verify both the row clock and wrist pixels."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
import os
import logging
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any
import zipfile

ROOT = Path(os.environ.get("PI05_TRACK3_ROOT", str(Path(__file__).resolve().parents[2])))
DELL = Path(os.environ.get("PI05_REMOTE_TRACK3_ROOT", "./workspace/track3"))
DELL_PYTHON = os.environ.get("PI05_REMOTE_PYTHON", "python3")
EPISODE = "train_131_000"
ROWS, HEIGHT, WIDTH = 1836, 144, 192
NAME = f"{EPISODE}_step12_base_rgb.npy"
SEALED = Path(os.environ.get("PI05_DATASET_ROOT", "./data/final80-v1")) / EPISODE / "data.npz"
TEACHER = Path(os.environ.get("PI05_TEACHER_ROOT", str(Path(__file__).resolve().parents[2] / "third_party/teacher-batch")))
RUNTIME = Path(os.environ.get("PI05_RUNTIME_ROOT", str(Path(__file__).resolve().parents[2] / "third_party/mac-runtime")))
sys.dont_write_bytecode = True
if sys.platform == "darwin":
    sys.path[:0] = [str(RUNTIME), str(TEACHER / "src"), str(TEACHER.parent / "action-expert/src")]
import numpy as np

LOGGER = logging.getLogger(__name__)


def file_sha(path: Path) -> str:
    """Return the SHA-256 of the serialized file including its header."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_sha(array: np.ndarray) -> str:
    """Return the SHA-256 of contiguous C-order array values."""
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def sealed_prefix(path: Path = SEALED, rows: int = ROWS) -> dict[str, np.ndarray]:
    """Read only the three required NPY member prefixes from the sealed ZIP.

    Args:
        path: Sealed episode archive.
        rows: Number of leading observation rows to extract.

    Returns:
        Time, state and wrist observations for rows zero through ``rows - 1``.
    """
    output = {}
    with zipfile.ZipFile(path) as archive:
        for key, tail, expected in (("time_s", (), np.float64), ("state", (20,), np.float32),
                                    ("rgb", (HEIGHT, WIDTH, 3), np.uint8)):
            with archive.open(key + ".npy") as member:
                version = np.lib.format.read_magic(member)
                reader = {(1, 0): np.lib.format.read_array_header_1_0,
                          (2, 0): np.lib.format.read_array_header_2_0}[version]
                shape, fortran, dtype = reader(member)
                if fortran or shape[0] < rows or shape[1:] != tail or dtype != expected:
                    raise ValueError(f"Invalid sealed {key} header: {shape}, {dtype}")
                count = rows * int(np.prod(tail, dtype=np.int64))
                output[key] = np.frombuffer(member.read(count * dtype.itemsize), dtype,
                                            count=count).reshape(rows, *tail)
    return output


def sidecar_filename(episode: str) -> str:
    """Return the canonical Step 1–2 base-RGB sidecar filename for an episode."""
    return f"{episode}_step12_base_rgb.npy"


def sidecar_manifest_filename(episode: str) -> str:
    """Return the canonical Step 1–2 sidecar manifest filename for an episode."""
    return f"{episode}_step12_manifest.json"


def _remote_sealed_sha(host: str, episode: str) -> str:
    remote_path = f"{os.environ.get('PI05_DATASET_ROOT', './data/final80-v1')}/{episode}/data.npz"
    cmd = ["ssh", "-T", "-o", "BatchMode=yes", host,
           f"sha256sum {shlex.quote(remote_path)} | awk '{{print $1}}'"]
    return subprocess.check_output(cmd, text=True).strip()


def _download(host: str, path: Path, episode: str = EPISODE, rows: int = ROWS) -> None:
    command = ["env", "CUDA_VISIBLE_DEVICES=", f"TMPDIR={DELL}/tmp", DELL_PYTHON, "-B",
               str(DELL / "code" / Path(__file__).name), "--stream-sealed",
               "--episode", episode, "--rows", str(rows)]
    with path.open("wb") as output:
        subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", host, shlex.join(command)],
                       check=True, stdout=output)


def _groups(model: Any) -> dict[str, np.ndarray]:
    names = [model.body(i).name for i in model.geom_bodyid]
    # Unity scene nodes 52 (xiaoche) and 10 (dkj) are the vehicle and engraver.
    arm = {"base_link", "shoulder_Link", "upperarm_Link", "forearm_Link",
           "wrist1_Link", "wrist2_Link", "wrist3_Link"}
    return {"arm": np.isin(names, list(arm)), "gripper": np.char.startswith(names, "hand_"),
            "AGV": np.isin(names, [f"unity_{i:04d}" for i in range(52, 57)]),
            "UAV": np.equal(names, "unity_0050"),
            "curving_station": np.isin(names, [f"unity_{i:04d}" for i in range(10, 18)])}


def _preview(rows: dict[str, np.ndarray], base: np.ndarray, wrist: np.ndarray,
             episode: str = EPISODE) -> list[int]:
    from PIL import Image, ImageDraw
    phases = ["row 0", "pick_pregrasp", "pick_descend", "pick_close", "pick_lift", "place_lower"]
    indexes = [0, *(int(np.flatnonzero(rows["phase"] == name)[-1]) for name in phases[1:])]
    board = Image.new("RGB", (WIDTH * len(indexes), 2 * HEIGHT + 26), "#17232d")
    draw = ImageDraw.Draw(board)
    for col, (name, index) in enumerate(zip(phases, indexes, strict=True)):
        x = WIDTH * col
        draw.text((x + 3, 6), f"{name} | {index} | {rows['time_s'][index]:.2f}s", fill="white")
        board.paste(Image.fromarray(base[index]), (x, 26))
        board.paste(Image.fromarray(wrist[index]), (x, HEIGHT + 26))
    out_name = "dualcam_sample_preview.png" if episode == EPISODE else f"dualcam_preview_{episode}.png"
    board.save(ROOT / "tmp" / out_name)
    return indexes


def export(host: str, episode: str = EPISODE, *, verify_visibility_stride: int = 1) -> None:
    """Generate the sidecar using the original teacher physics and export-time renderer.

    Args:
        host: Dell SSH alias containing the read-only sealed dataset.
        episode: Admitted training episode name (e.g. ``train_131_000``).
        verify_visibility_stride: Check panoramic object visibility every N frames (always includes endpoints).
    """
    import mujoco
    import eight_step
    from common import CAMERA, STATE_FIELDS, observe_state, read_json
    from render import Renderer
    source = TEACHER / "reference_131"
    original = TEACHER / "attempts_codec_resumable" / episode
    stats = TEACHER / "full_train_v002/statistics.json"
    physical = read_json(original / "result.json")
    meta = read_json(source / "source.json")
    if (file_sha(stats) != physical["teacher_codec_stats_sha256"]
            or file_sha(source / "source.json") != physical["source_manifest_sha256"]
            or file_sha(Path(meta["scene"])) != meta["scene_sha256"]):
        raise ValueError(f"Original teacher/export provenance mismatch for {episode}")
    evidence = original / "aligned_states.npz"
    if not evidence.exists():
        replay = ROOT / "tmp" / f"teacher-replay-{episode}"
        if not (replay / "result.json").exists():
            eight_step.run(source, replay, episode, codec_stats=stats)
        trial = read_json(replay / "result.json")
        evidence = replay / "aligned_states.npz"
        if not trial["accepted"] or file_sha(evidence) != trial["aligned_states_sha256"]:
            raise ValueError(f"Replayed trajectory invalid for {episode}")
    if file_sha(evidence) != physical["aligned_states_sha256"]:
        raise ValueError(f"Aligned states digest mismatch for {episode}")
    with np.load(evidence, allow_pickle=False) as saved:
        pair1 = np.flatnonzero(saved["pair"] == 1)
        row_count = int(len(pair1))
        if not row_count or not np.array_equal(pair1, np.arange(row_count)):
            raise ValueError(f"Unexpected pair boundary for {episode}: {row_count}")
        rows = {key: saved[key][:row_count] for key in (*STATE_FIELDS, "time_s", "dt_s", "phase", "state")}
    local_sealed = TEACHER / "full_batch_codec_stable" / episode / "data.npz"
    sealed_remote_sha = _remote_sealed_sha(host, episode)
    if local_sealed.exists() and file_sha(local_sealed) == sealed_remote_sha:
        sealed = sealed_prefix(local_sealed, rows=row_count)
    else:
        check = ROOT / "tmp" / f"sealed-prefix-{episode}.npz"
        _download(host, check, episode=episode, rows=row_count)
        with np.load(check, allow_pickle=False) as archive:
            sealed = {key: archive[key] for key in ("rgb", "time_s", "state")}
    if not np.array_equal(rows["time_s"], sealed["time_s"]):
        raise ValueError(f"Sealed time clock differs for {episode}")
    model = mujoco.MjModel.from_xml_path(meta["scene"])
    data = mujoco.MjData(model)
    rendered = np.empty_like(sealed["rgb"])
    (ROOT / "tmp").mkdir(parents=True, exist_ok=True)
    (ROOT / "data").mkdir(parents=True, exist_ok=True)
    pending = ROOT / "tmp" / f"base-{episode}.pending.npy"
    base = np.lib.format.open_memmap(pending, "w+", np.uint8, shape=rendered.shape)
    groups = _groups(model)
    counts: dict[str, list[int]] = {key: [] for key in groups}
    checked_vis = 0
    observed = np.empty_like(sealed["state"])
    with closing(Renderer(model, camera=CAMERA, width=WIDTH, height=HEIGHT)) as wrist, closing(
            Renderer(model, camera=None, width=WIDTH, height=HEIGHT)) as panorama:
        for i, t in enumerate(rows["time_s"]):
            for field in STATE_FIELDS:
                getattr(data, field)[:] = rows[field][i]
            model.opt.timestep = float(rows["dt_s"][i])
            data.time = float(t)
            mujoco.mj_forward(model, data)
            observed[i] = observe_state(model, data)
            rendered[i] = wrist.render(data)
            if not np.array_equal(rendered[i], sealed["rgb"][i]):
                diff = np.abs(rendered[i].astype(np.int16) - sealed["rgb"][i])
                raise ValueError(f"{episode} wrist mismatch at row {i}, max intensity difference {diff.max()}")
            base[i] = panorama.render(data)
            if verify_visibility_stride <= 1 or i % verify_visibility_stride == 0 or i == row_count - 1:
                checked_vis += 1
                for key, mask in groups.items():
                    alpha = model.geom_rgba[mask, 3].copy()
                    model.geom_rgba[mask, 3] = 0
                    try:
                        hidden = panorama.render(data)
                    finally:
                        model.geom_rgba[mask, 3] = alpha
                    counts[key].append(int(np.any(base[i] != hidden, axis=2).sum()))
            if i % 600 == 0:
                LOGGER.info("%s: verified wrist row %d/%d", episode, i, row_count)
    err = float(np.max(np.abs(observed - sealed["state"])))
    if not err < 1e-5 or not np.array_equal(observed, rows["state"]):
        raise ValueError(f"{episode} state alignment failed: {err}")
    base.flush()
    preview = _preview(rows, base, rendered, episode=episode)
    visibility = {key: {"visible_rows": sum(v > 0 for v in values), "checked_rows": checked_vis,
                        "min_pixels": min(values), "max_pixels": max(values),
                        "first_missing_row": next((i for i, v in enumerate(values) if v == 0), None)}
                  for key, values in counts.items()}
    if any(item["visible_rows"] != checked_vis for item in visibility.values()):
        raise ValueError(f"{episode} panorama framing failed: {visibility}")
    out_file = sidecar_filename(episode)
    sealed_path = Path(os.environ.get("PI05_DATASET_ROOT", "./data/final80-v1")) / episode / "data.npz"
    manifest = {"episode": episode, "rows": row_count, "row_start": 0, "row_stop_exclusive": row_count,
                "camera": None, "width": WIDTH, "height": HEIGHT, "dtype": "uint8",
                "base_rgb_file": out_file, "base_rgb_sha256": file_sha(pending),
                "base_rgb_values_sha256": array_sha(base), "sealed_path": str(sealed_path),
                "sealed_npz_sha256": sealed_remote_sha,
                "original_result_sha256": file_sha(original / "result.json"),
                "teacher_codec_stats_sha256": file_sha(stats), "source_sha256": file_sha(source / "source.json"),
                "trajectory_sha256": file_sha(evidence), "scene_sha256": meta["scene_sha256"],
                "mujoco_version": mujoco.__version__, "preview_rows": preview,
                "base_visibility": visibility, "alignment": {
                    "time_exact": True, "max_time_abs_diff_s": 0.0, "state_max_abs_diff": err,
                    "sealed_state_sha256": array_sha(sealed["state"]), "replay_state_sha256": array_sha(observed),
                    "sealed_time_sha256": array_sha(sealed["time_s"]), "replay_time_sha256": array_sha(rows["time_s"]),
                    "sealed_wrist_sha256": array_sha(sealed["rgb"]), "replay_wrist_sha256": array_sha(rendered),
                    "identical_frames": row_count, "identical_pixels": row_count * HEIGHT * WIDTH,
                    "total_pixels": row_count * HEIGHT * WIDTH, "identical_pixel_fraction": 1.0,
                    "max_intensity_diff": 0}}
    pending.replace(ROOT / "data" / out_file)
    dest = ROOT / "data" / sidecar_manifest_filename(episode)
    tmp = dest.with_suffix(".pending")
    tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    tmp.replace(dest)
    if episode == EPISODE:
        legacy = ROOT / "data/sidecar_manifest.json"
        if not legacy.exists():
            legacy.write_text(dest.read_text())
    LOGGER.info("%s alignment verified (%d rows); visibility=%s", episode, row_count, visibility)


def main() -> None:
    """Export Mac sidecars or stream just the sealed slices from Dell."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("PI05_REMOTE_HOST", "gpu-server"))
    parser.add_argument("--stream-sealed", action="store_true")
    parser.add_argument("--episode", default=EPISODE)
    parser.add_argument("--episodes", nargs="+")
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--visibility-stride", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.stream_sealed:
        sealed_path = Path(os.environ.get("PI05_DATASET_ROOT", "./data/final80-v1")) / args.episode / "data.npz"
        np.savez_compressed(sys.stdout.buffer, **sealed_prefix(sealed_path, rows=args.rows))
    else:
        targets = args.episodes or [args.episode]
        for ep in targets:
            export(args.host, ep, verify_visibility_stride=args.visibility_stride)


if __name__ == "__main__":
    main()

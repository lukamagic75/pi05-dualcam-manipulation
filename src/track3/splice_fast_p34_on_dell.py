"""Splice Pair 1-2 sealed data with streamed fast Pair 3-4 simulation on remote GPU host."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import logging
from pathlib import Path
import sys
import zipfile
import zlib

import numpy as np

SEALED_DATASET = Path(os.environ.get("PI05_DATASET_ROOT", "./data/final80-v1"))
SEALED_SIDECAR = Path(os.environ.get("PI05_SEALED_SIDECAR", "./data/data_full80"))
DEFAULT_OUT_DATASET = Path(os.environ.get("PI05_FAST_DATASET_ROOT", "./data/final80-v2-fast-p34"))
DEFAULT_OUT_SIDECAR = Path(os.environ.get("PI05_FAST_SIDECAR_DIR", "./data/data_fast_p34_sidecar"))
BREAKPOINT_ROW = 3985
HORIZON = 8
PERIOD = 0.04
HEIGHT, WIDTH, CHANNELS = 144, 192, 3
LANGUAGE = "把无人机从AGV送到雕刻位，把托盘从AGV送到传送带，把无人机从雕刻位送到装配位，再把无人机放入传送带上的同一托盘"
TASK_KEYS = [
    "HMIRobotCatchAUVFromAGV", "HMIRobotPutDownAUVIntoCurving",
    "HMIRobotCatchTrayFromAGV", "HMIRobotPutDownTrayIntoTransferband",
    "HMIRobotCatchAUVFromCurving", "HMIRobotPutDownAUVIntoAssembly",
    "HMIRobotCatchAUVFromAssembly", "HMIRobotPutDownAUVIntoTransferband",
]
LOGGER = logging.getLogger(__name__)


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def _array_sha(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    mv = memoryview(np.ascontiguousarray(arr)).cast("B")
    step = 16 << 20
    for off in range(0, len(mv), step):
        h.update(mv[off:off + step])
    return h.hexdigest()


def _unpack_wire_payload(raw: bytes) -> tuple[dict, dict[str, np.ndarray], bytes, bytes]:
    sections: list[bytes] = []
    pos = 0
    for _ in range(4):
        if pos + 8 > len(raw):
            raise ValueError("Truncated wire payload header")
        size = int.from_bytes(raw[pos:pos + 8], "little")
        pos += 8
        if pos + size > len(raw):
            raise ValueError("Truncated wire payload body")
        sections.append(raw[pos:pos + size])
        pos += size
    if pos != len(raw):
        raise ValueError("Trailing bytes in wire payload")
    meta = json.loads(sections[0].decode("utf-8"))
    with np.load(io.BytesIO(sections[1]), allow_pickle=False) as arc:
        p34 = {k: arc[k] for k in arc.files}
    return meta, p34, sections[2], sections[3]


def _delta_decompress_rgb(blob: bytes, rows: int, expected_sha256: str) -> np.ndarray:
    raw = zlib.decompress(blob)
    expected_bytes = rows * HEIGHT * WIDTH * CHANNELS
    if len(raw) != expected_bytes:
        raise ValueError(f"Decoded RGB size mismatch: {len(raw)} != {expected_bytes}")
    delta = np.frombuffer(raw, dtype=np.uint8).reshape((rows, HEIGHT, WIDTH, CHANNELS))
    out = np.cumsum(delta, axis=0, dtype=np.uint8)
    got_sha = _array_sha(out)
    if got_sha != expected_sha256:
        raise ValueError(f"RGB SHA mismatch: {got_sha} != {expected_sha256}")
    return out


def _encode_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    pending = path.with_suffix(".npz.pending")
    pending.unlink(missing_ok=True)
    try:
        with zipfile.ZipFile(pending, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as z:
            for name, value in arrays.items():
                with z.open(name + ".npy", "w", force_zip64=True) as f:
                    np.lib.format.write_array(f, np.asarray(value), allow_pickle=False)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def splice_episode(episode: str, out_dataset: Path, out_sidecar: Path) -> None:
    raw = sys.stdin.buffer.read()
    meta, p34, wrist_blob, base_blob = _unpack_wire_payload(raw)
    if meta["episode"] != episode:
        raise ValueError(f"Episode mismatch: {meta['episode']} != {episode}")
    rows_p34 = int(meta["rows_p34"])
    if _array_sha(p34["state"]) != meta["state_sha256"] or _array_sha(p34["endpoint"]) != meta["endpoint_sha256"]:
        raise ValueError(f"{episode}: state/endpoint SHA mismatch")
    wrist_p34 = _delta_decompress_rgb(wrist_blob, rows_p34, meta["wrist_values_sha256"])
    base_p34 = _delta_decompress_rgb(base_blob, rows_p34, meta["base_values_sha256"])

    sealed_npz = SEALED_DATASET / episode / "data.npz"
    sealed_base_npy = SEALED_SIDECAR / f"{episode}_full8_base_rgb.npy"
    with np.load(sealed_npz, allow_pickle=False) as d:
        s_time = d["time_s"][:BREAKPOINT_ROW]
        s_state = d["state"][:BREAKPOINT_ROW]
        s_endp = d["action"][:BREAKPOINT_ROW, 0].copy()
        s_phase = d["phase"][:BREAKPOINT_ROW]
        s_step = d["source_step"][:BREAKPOINT_ROW]
        s_rgb = d["rgb"][:BREAKPOINT_ROW]
        row3985_state = d["state"][BREAKPOINT_ROW]
        row3985_wrist = d["rgb"][BREAKPOINT_ROW]

    sealed_base_mm = np.load(sealed_base_npy, allow_pickle=False, mmap_mode="r")
    s_base = np.asarray(sealed_base_mm[:BREAKPOINT_ROW], dtype=np.uint8)
    row3985_base = np.asarray(sealed_base_mm[BREAKPOINT_ROW], dtype=np.uint8)
    del sealed_base_mm

    if float(np.max(np.abs(p34["state"][0] - row3985_state))) >= 1e-5:
        raise ValueError(f"{episode}: boundary row {BREAKPOINT_ROW} state mismatch")
    if int(np.abs(wrist_p34[0].astype(np.int16) - row3985_wrist).max()) != 0:
        raise ValueError(f"{episode}: boundary row {BREAKPOINT_ROW} wrist pixel mismatch")
    if int(np.abs(base_p34[0].astype(np.int16) - row3985_base).max()) != 0:
        raise ValueError(f"{episode}: boundary row {BREAKPOINT_ROW} base pixel mismatch")

    time_s = np.concatenate([s_time, p34["time_s"]])
    state = np.concatenate([s_state, p34["state"]], axis=0).astype(np.float32)
    endpoint = np.concatenate([s_endp, p34["endpoint"]], axis=0).astype(np.float32)
    phase = np.concatenate([s_phase.astype("<U16"), p34["phase"].astype("<U16")]).astype("<U16")
    source_step = np.concatenate([s_step, p34["source_step"]]).astype(np.int64)
    rgb = np.concatenate([s_rgb, wrist_p34], axis=0).astype(np.uint8)
    full_base = np.concatenate([s_base, base_p34], axis=0).astype(np.uint8)

    n = len(time_s)
    if len(endpoint) != n - 1 or len(state) != n or len(rgb) != n or len(full_base) != n:
        raise ValueError(f"{episode}: spliced length mismatch n={n}, ctrl={len(endpoint)}")
    if not np.allclose(time_s, np.arange(n) * PERIOD, rtol=0.0, atol=1e-6):
        raise ValueError(f"{episode}: spliced time_s not uniform 25Hz")
    if not (np.array_equal(np.unique(source_step), np.arange(1, 9)) and np.all(np.diff(source_step) >= 0)):
        raise ValueError(f"{episode}: invalid spliced source_step progression")

    ids = np.arange(n)[:, None] + np.arange(HORIZON)
    mask = ids < len(endpoint)
    action = np.zeros((n, HORIZON, 10), dtype=np.float32)
    action[mask] = endpoint[ids[mask]]
    act_ids = np.where(mask, ids, -1)
    query_times_s = time_s[:, None] + PERIOD * np.arange(1, HORIZON + 1)

    ep_dir = out_dataset / episode
    ep_dir.mkdir(parents=True, exist_ok=True)
    _encode_npz_atomic(
        ep_dir / "data.npz",
        {
            "time_s": time_s,
            "state": state,
            "action": action,
            "action_mask": mask,
            "control_index": act_ids,
            "query_times_s": query_times_s,
            "phase": phase,
            "source_step": source_step,
            "rgb": rgb,
        },
    )
    export_rec = {
        "episode": episode,
        "split": "train",
        "rows": n,
        "usable_rows": int(mask.any(1).sum()),
        "full_chunks": int(mask.all(1).sum()),
        "source_steps": list(range(1, 9)),
        "p34_records": meta["records"],
    }
    (ep_dir / "export.json").write_text(json.dumps(export_rec, indent=2) + "\n")

    out_sidecar.mkdir(parents=True, exist_ok=True)
    npy_name = f"{episode}_full8_base_rgb.npy"
    npy_pending = out_sidecar / f".{npy_name}.pending"
    npy_final = out_sidecar / npy_name
    npy_pending.unlink(missing_ok=True)
    try:
        mm = np.lib.format.open_memmap(npy_pending, mode="w+", dtype=np.uint8, shape=full_base.shape)
        mm[:] = full_base
        mm.flush()
        del mm
        base_file_sha = _file_sha(npy_pending)
        npy_pending.replace(npy_final)
    finally:
        npy_pending.unlink(missing_ok=True)

    manifest = {
        "episode": episode,
        "rows": n,
        "row_start": 0,
        "row_stop_exclusive": n,
        "camera": None,
        "width": WIDTH,
        "height": HEIGHT,
        "dtype": "uint8",
        "base_rgb_file": npy_name,
        "base_rgb_sha256": base_file_sha,
        "base_rgb_values_sha256": _array_sha(full_base),
        "breakpoint_row": BREAKPOINT_ROW,
        "alignment": {"time_exact": True},
        "p34_records": meta["records"],
    }
    mpath = out_sidecar / f"{episode}_full8_manifest.json"
    mpending = out_sidecar / f".{episode}_full8_manifest.pending"
    mpending.write_text(json.dumps(manifest, indent=2) + "\n")
    mpending.replace(mpath)
    LOGGER.info("Spliced %s cleanly: rows=%d, data.npz=%.1fMB", episode, n, (ep_dir / "data.npz").stat().st_size / 1e6)


def finalize_dataset(out_dataset: Path, out_sidecar: Path, ref_stats: Path) -> None:
    sealed_manifest = json.loads((SEALED_DATASET / "dataset_manifest.json").read_text())
    records = []
    for orig in sealed_manifest["episode_records"]:
        ep = orig["episode"]
        ep_export_path = out_dataset / ep / "export.json"
        if not ep_export_path.exists():
            raise FileNotFoundError(f"Missing spliced episode: {ep_export_path}")
        ep_export = json.loads(ep_export_path.read_text())
        rec = dict(orig)
        rec["rows"] = ep_export["rows"]
        rec["usable_rows"] = ep_export["usable_rows"]
        rec["full_chunks"] = ep_export["full_chunks"]
        rec["p34_records"] = ep_export["p34_records"]
        records.append(rec)

    out_manifest = {
        "dataset_schema": "mujoco_uav_first_transfer_v2_fast_p34",
        "task": "continuous_eight_steps_131",
        "manifest_state": "admitted",
        "language": LANGUAGE,
        "source_step_order": TASK_KEYS,
        "episode_records": records,
    }
    (out_dataset / "dataset_manifest.json").write_text(json.dumps(out_manifest, indent=2, ensure_ascii=False) + "\n")

    # Verify with real Track3Dataset loader + check stats coverage vs ref_stats.
    sys.path[:0] = [
        str(Path(__file__).resolve().parents[1] / "track3"),
        str(Path(__file__).resolve().parents[1] / "plan_b"),
    ]
    from track3_data import Track3Dataset  # type: ignore

    ep_names = [r["episode"] for r in records]
    ds = Track3Dataset(ep_names, tuple(range(1, 9)), root=out_dataset, sidecar_dir=out_sidecar)
    print(f"Track3Dataset verified: episodes={len(ds.episodes)}, total_refs={len(ds)}")

    stats = json.loads(ref_stats.read_text())
    s_q01 = np.array(stats["observation.state"]["q01"], dtype=np.float32)
    s_q99 = np.array(stats["observation.state"]["q99"], dtype=np.float32)
    a_q01 = np.array(stats["action"]["q01"], dtype=np.float32)
    a_q99 = np.array(stats["action"]["q99"], dtype=np.float32)

    all_states = np.concatenate([ds._episodes[e].state for e in ep_names], axis=0)
    # Use raw state (velocities zeroed dims 10:20 ignored in zero_state_velocities runs)
    s_oor = ((all_states[:, :10] < s_q01[:10]) | (all_states[:, :10] > s_q99[:10])).mean(axis=0)
    print("State q01..q99 out-of-range frac (pos dims 0..9):", np.round(s_oor, 4).tolist())

    # Check Pair 3-4 50-step delta action coverage at stride=10 rows
    a_deltas = []
    for ep in ep_names[::4]:
        ep_obj = ds._episodes[ep]
        for row in range(BREAKPOINT_ROW, len(ep_obj.rows) - 1, 20):
            w = ds.window(ep, int(ep_obj.rows[row]), training=False)
            a_deltas.append(w.action[w.action_mask])
    cat_a = np.concatenate(a_deltas, axis=0)
    a_oor = ((cat_a < a_q01) | (cat_a > a_q99)).mean(axis=0)
    print("Pair 3-4 action delta q01..q99 out-of-range frac (dims 0..9):", np.round(a_oor, 4).tolist(), "max_frac=", float(a_oor.max()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("splice")
    sp.add_argument("--episode", required=True)
    sp.add_argument("--out-dataset", type=Path, default=DEFAULT_OUT_DATASET)
    sp.add_argument("--out-sidecar", type=Path, default=DEFAULT_OUT_SIDECAR)
    fn = sub.add_parser("finalize")
    fn.add_argument("--out-dataset", type=Path, default=DEFAULT_OUT_DATASET)
    fn.add_argument("--out-sidecar", type=Path, default=DEFAULT_OUT_SIDECAR)
    fn.add_argument("--ref-stats", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.cmd == "splice":
        splice_episode(args.episode, args.out_dataset, args.out_sidecar)
    else:
        finalize_dataset(args.out_dataset, args.out_sidecar, args.ref_stats)


if __name__ == "__main__":
    main()

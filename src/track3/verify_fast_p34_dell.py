"""Verify 80-episode fast-p34 dataset completeness, SHA integrity, and sample alignment on remote GPU host."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

SEALED_DATASET = Path(os.environ.get("PI05_DATASET_ROOT", "./data/final80-v1"))
SEALED_SIDECAR = Path(os.environ.get("PI05_SEALED_SIDECAR", "./data/data_full80"))
OUT_DATASET = Path(os.environ.get("PI05_FAST_DATASET_ROOT", "./data/final80-v2-fast-p34"))
OUT_SIDECAR = Path(os.environ.get("PI05_FAST_SIDECAR_DIR", "./data/data_fast_p34_sidecar"))
BREAKPOINT_ROW = 3985
EXPECTED_ROWS = 7987
PERIOD = 0.04


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def check_one(ep: str, out_dataset: Path, out_sidecar: Path, expected_rows: int) -> tuple[str, bool, str]:
    npz_path = out_dataset / ep / "data.npz"
    exp_path = out_dataset / ep / "export.json"
    man_path = out_sidecar / f"{ep}_full8_manifest.json"
    npy_path = out_sidecar / f"{ep}_full8_base_rgb.npy"
    for p in (npz_path, exp_path, man_path, npy_path):
        if not p.exists() or p.stat().st_size == 0:
            return ep, False, f"missing_or_empty:{p.name}"

    man = json.loads(man_path.read_text())
    exp = json.loads(exp_path.read_text())
    if int(man.get("rows", -1)) != expected_rows or int(exp.get("rows", -1)) != expected_rows:
        return ep, False, f"rows_mismatch:{man.get('rows')}/{exp.get('rows')}!={expected_rows}"
    if not man.get("alignment", {}).get("time_exact"):
        return ep, False, "time_exact_false"
    if file_sha(npy_path) != man.get("base_rgb_sha256"):
        return ep, False, "base_rgb_sha_mismatch"

    recs = man.get("p34_records", [])
    if len(recs) != 2 or not all(r.get("success") for r in recs):
        return ep, False, "p34_gate_failed"
    for r in recs:
        if float(r["peak_penetration_mm"]["robot_environment"]) > 0.0:
            return ep, False, f"robot_env={r['peak_penetration_mm']['robot_environment']}"

    with np.load(npz_path, allow_pickle=False) as d:
        if len(d["time_s"]) != expected_rows or d["rgb"].shape != (expected_rows, 144, 192, 3):
            return ep, False, f"npz_shape_mismatch:{d['rgb'].shape}"
    return ep, True, "ok"


def spot_check_alignment(ep: str, out_dataset: Path, out_sidecar: Path, expected_rows: int) -> str:
    with np.load(out_dataset / ep / "data.npz", allow_pickle=False) as new_d, \
            np.load(SEALED_DATASET / ep / "data.npz", allow_pickle=False) as old_d:
        new_t = new_d["time_s"]
        if not np.allclose(new_t, np.arange(expected_rows) * PERIOD, rtol=0.0, atol=1e-6):
            raise ValueError(f"{ep}: non-uniform time_s")
        st = new_d["source_step"]
        if not (np.array_equal(np.unique(st), np.arange(1, 9)) and np.all(np.diff(st) >= 0)):
            raise ValueError(f"{ep}: invalid source_step")
        state_diff = float(np.max(np.abs(new_d["state"][BREAKPOINT_ROW] - old_d["state"][BREAKPOINT_ROW])))
        wrist_diff = int(np.abs(new_d["rgb"][BREAKPOINT_ROW].astype(np.int16) - old_d["rgb"][BREAKPOINT_ROW]).max())
        p12_wrist_diff = int(np.abs(new_d["rgb"][:BREAKPOINT_ROW].astype(np.int16) - old_d["rgb"][:BREAKPOINT_ROW]).max())
        p3_rel = int(np.flatnonzero(new_d["phase"] == "release")[0])
        p3_clear = int(np.flatnonzero(new_d["phase"] == "place_clear")[0])
        h_rel_end = np.round(new_d["state"][p3_clear, 6:9], 3).tolist()

    new_b = np.load(out_sidecar / f"{ep}_full8_base_rgb.npy", allow_pickle=False, mmap_mode="r")
    old_b = np.load(SEALED_SIDECAR / f"{ep}_full8_base_rgb.npy", allow_pickle=False, mmap_mode="r")
    base_diff = int(np.abs(np.asarray(new_b[BREAKPOINT_ROW], dtype=np.int16) - np.asarray(old_b[BREAKPOINT_ROW], dtype=np.int16)).max())
    return (f"{ep}: rows={expected_rows}, t_end={new_t[-1]:.2f}s, "
            f"p12_wrist_diff={p12_wrist_diff}, b3985_state_diff={state_diff:.2e}, "
            f"b3985_rgb_diff={wrist_diff}/{base_diff}, p3_release_end_hand={h_rel_end}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dataset", type=Path, default=OUT_DATASET)
    parser.add_argument("--out-sidecar", type=Path, default=OUT_SIDECAR)
    parser.add_argument("--expected-rows", type=int, default=EXPECTED_ROWS)
    args = parser.parse_args()

    sealed_manifest = json.loads((SEALED_DATASET / "dataset_manifest.json").read_text())
    expected_eps = [r["episode"] for r in sealed_manifest["episode_records"]]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda ep: check_one(ep, args.out_dataset, args.out_sidecar, args.expected_rows), expected_eps))
    failed = [(ep, msg) for ep, ok, msg in results if not ok]
    print(f"VERIFIED_EPISODES: {len(results) - len(failed)}/{len(expected_eps)}, FAILED: {len(failed)}")
    if failed:
        for ep, msg in failed[:10]:
            print(f"  FAIL {ep}: {msg}")
        sys.exit(1)
    for ep in ("train_131_000", "train_131_div_098"):
        print("SPOT_CHECK:", spot_check_alignment(ep, args.out_dataset, args.out_sidecar, args.expected_rows))


if __name__ == "__main__":
    main()

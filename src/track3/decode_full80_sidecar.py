"""Decode bit-exact temporal-delta zlib streams into full 8-stage base_rgb sidecars on remote GPU host."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import logging
from pathlib import Path
import sys
import zlib

import numpy as np

DATA_DIR = Path(os.environ.get("PI05_SIDECAR_DIR", "./data/data_full80"))
HEIGHT, WIDTH, CHANNELS = 144, 192, 3
LOGGER = logging.getLogger(__name__)


def file_sha(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def array_sha(arr: np.ndarray) -> str:
    """Return the SHA-256 hex digest of contiguous C-order array bytes."""
    h = hashlib.sha256()
    mv = memoryview(np.ascontiguousarray(arr)).cast("B")
    step = 16 << 20
    for offset in range(0, len(mv), step):
        h.update(mv[offset:offset + step])
    return h.hexdigest()


def decode_stream(episode: str, rows: int, expected_values_sha256: str, meta_json: str,
                  out_dir: Path = DATA_DIR, compressed: bytes | None = None) -> Path:
    """Reconstruct an exact uint8 (rows, 144, 192, 3) .npy sidecar and verify SHA-256."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = sys.stdin.buffer.read() if compressed is None else compressed
    raw = zlib.decompress(payload)
    expected_bytes = rows * HEIGHT * WIDTH * CHANNELS
    if len(raw) != expected_bytes:
        raise ValueError(f"{episode}: decoded size {len(raw)} != expected {expected_bytes}")
    delta = np.frombuffer(raw, dtype=np.uint8).reshape((rows, HEIGHT, WIDTH, CHANNELS))
    out_name = f"{episode}_full8_base_rgb.npy"
    pending = out_dir / f".{out_name}.pending"
    pending.unlink(missing_ok=True)
    try:
        arr = np.lib.format.open_memmap(pending, mode="w+", dtype=np.uint8,
                                        shape=(rows, HEIGHT, WIDTH, CHANNELS))
        np.cumsum(delta, axis=0, dtype=np.uint8, out=arr)
        arr.flush()
        del arr
        ro = np.load(pending, allow_pickle=False, mmap_mode="r")
        got_values_sha = array_sha(ro)
        del ro
        if got_values_sha != expected_values_sha256:
            raise ValueError(f"{episode}: decoded values SHA mismatch {got_values_sha} != {expected_values_sha256}")
        npy_sha = file_sha(pending)
        final_npy = out_dir / out_name
        pending.replace(final_npy)
    finally:
        pending.unlink(missing_ok=True)

    meta = json.loads(meta_json)
    meta.update({
        "episode": episode,
        "rows": rows,
        "row_start": 0,
        "row_stop_exclusive": rows,
        "camera": None,
        "width": WIDTH,
        "height": HEIGHT,
        "dtype": "uint8",
        "base_rgb_file": out_name,
        "base_rgb_sha256": npy_sha,
        "base_rgb_values_sha256": got_values_sha,
    })
    mpath = out_dir / f"{episode}_full8_manifest.json"
    mpending = out_dir / f".{episode}_full8_manifest.pending"
    mpending.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    mpending.replace(mpath)
    LOGGER.info("Decoded %s (%d rows, %.2f MB -> %.1f MB, sha=%s)",
                episode, rows, len(payload) / 1e6, final_npy.stat().st_size / 1e6, npy_sha[:12])
    return mpath


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--values-sha256", required=True)
    parser.add_argument("--meta-json", required=True)
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    decode_stream(args.episode, args.rows, args.values_sha256, args.meta_json, out_dir=args.out_dir)


if __name__ == "__main__":
    main()

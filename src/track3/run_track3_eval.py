"""Run the unchanged 131 MuJoCo gates with two live cameras and one persistent SSH actor."""
from __future__ import annotations

import argparse
import base64
from collections.abc import Iterator
from contextlib import closing, contextmanager
import hashlib
import json
import os
import logging
import math
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys
for _p in (str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'plan_b')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from typing import Any, BinaryIO
from uuid import uuid4

from track3_data import ROOT
from export_dualcam_sidecar import DELL, DELL_PYTHON, HEIGHT, WIDTH
import run_plan_b_eval as ev
import numpy as np

SCHEMA = "plan-b-dualcam-actor-v1"
LOGGER = logging.getLogger(__name__)


class ActorClient(ev.ActorClient):
    """Exchange both query images with a Dell actor and retain its decoded-byte receipts."""

    def __init__(self, process: subprocess.Popen[bytes], phases: np.ndarray, timeout_s: float,
                 dummy: bool, *, commit: int = ev.COMMIT, steps: np.ndarray | None = None,
                 initial_receipt: dict[str, Any] | None = None) -> None:
        self.process, self.phases, self.timeout_s = process, phases, timeout_s
        self.commit, self.steps = commit, steps
        self.query_idx = 0
        self.base_image: np.ndarray | None = None
        self.hashes: list[tuple[str, str]] = []
        self.receipt = initial_receipt if initial_receipt is not None else self._receive()
        self.checkpoint_identity = self.receipt.get("model_sha256", "")
        if (self.receipt.get("schema") != SCHEMA or self.receipt.get("dummy") is not dummy
                or not re.fullmatch("[0-9a-f]{64}", self.checkpoint_identity)):
            raise RuntimeError("Invalid Track 3 actor receipt")

    def predict(self, rgb: np.ndarray, state: np.ndarray) -> np.ndarray:
        """Send the same-time wrist, panorama and proprioception over the persistent pipe."""
        if self.process.stdin is None or self.base_image is None:
            raise RuntimeError("Missing actor pipe or simultaneous base observation")
        images = (rgb, self.base_image)
        self.base_image = None
        request: dict[str, Any] = {"query_idx": self.query_idx, "state": state.tolist(),
                                   "rgb_hw": list(rgb.shape[:2])}
        for key, image in zip(("rgb", "base_rgb"), images, strict=True):
            request[key] = base64.b64encode(image).decode("ascii")
        slot = min(self.query_idx * self.commit, len(self.phases) - 1)
        if self.receipt["phase_prompts"]:
            request["phase"] = str(self.phases[slot])
        if self.receipt.get("step_prompts") and self.steps is not None:
            request["source_step"] = int(self.steps[slot])
        data = json.dumps(request, allow_nan=False, separators=(",", ":")).encode()
        self.process.stdin.write(struct.pack("!I", len(data)) + data)
        self.process.stdin.flush()
        response = self._receive()
        hashes = (hashlib.sha256(images[0]).hexdigest(), hashlib.sha256(images[1]).hexdigest())
        if (response.get("query_idx") != self.query_idx
                or hashes != (response.get("rgb_sha256"), response.get("base_rgb_sha256"))):
            raise RuntimeError("Actor did not acknowledge the submitted dual-camera observation")
        action = np.asarray(response["action"], dtype=np.float32)
        if action.shape != (8, 10) or not np.isfinite(action).all():
            raise RuntimeError("Actor returned an invalid physical action chunk")
        self.hashes.append(hashes)
        self.query_idx += 1
        return action


@contextmanager
def _connection(args: argparse.Namespace, phases: np.ndarray, log: BinaryIO,
                steps: np.ndarray | None = None) -> Iterator[ActorClient]:
    command = ["env", f"CUDA_VISIBLE_DEVICES={args.cuda_visible_device or ''}",
               f"TMPDIR={DELL}/tmp", "PYTHONDONTWRITEBYTECODE=1", "HF_HUB_OFFLINE=1",
               DELL_PYTHON, "-Bu", str(DELL / "code/eval_track3_actor.py"),
               "--weights", args.weights, "--device", args.actor_device,
               "--noise-avg", str(args.noise_avg), "--base-seed", str(args.base_seed)]
    command.extend(["--dummy"] if args.dummy else ["--export", args.export])
    ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15", args.host, shlex.join(command)]
    with subprocess.Popen(ssh, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log) as proc:
        try:
            yield ActorClient(proc, phases, args.actor_timeout, args.dummy, commit=args.commit, steps=steps)
        finally:
            if proc.stdin is not None:
                proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if proc.returncode:
            raise RuntimeError(f"SSH actor exit status {proc.returncode}")


@contextmanager
def _cameras(actor: ActorClient) -> Iterator[None]:
    class BothCameras:
        def __init__(self, model: ev.mujoco.MjModel) -> None:
            self.wrist = ev.Renderer(model)
            self.base = ev.Renderer(model, camera=None, width=WIDTH, height=HEIGHT)

        def render(self, data: ev.mujoco.MjData) -> np.ndarray:
            """Capture both cameras before the unchanged policy.predict call."""
            actor.base_image = self.base.render(data)
            return self.wrist.render(data)

        def close(self) -> None:
            """Release both CPU renderers."""
            self.base.close()
            self.wrist.close()

    original = ev.eight_step.Renderer
    ev.eight_step.Renderer = BothCameras
    try:
        yield
    finally:
        ev.eight_step.Renderer = original


def _archive(rollout: Path, trial: dict[str, Any], actor: ActorClient) -> None:
    path = rollout / "model_queries.npz"
    if ev.sha(path) != trial["model_queries_sha256"] or not actor.hashes:
        raise RuntimeError("No intact query evidence from the live simulator")
    with np.load(path, allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files}
    wrist, base = zip(*actor.hashes, strict=True)
    if not np.array_equal(arrays["rgb_sha256"], wrist):
        raise RuntimeError("Simulator and Dell wrist digests differ")
    arrays["base_rgb_sha256"] = np.asarray(base)
    pending = path.with_suffix(".pending.npz")
    np.savez_compressed(pending, **arrays)
    pending.replace(path)
    trial["model_queries_sha256"] = ev.sha(path)
    _json(rollout / "result.json", trial)


def _json(path: Path, value: dict[str, Any]) -> None:
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def _step_clock(phases: np.ndarray, boundaries: list[float]) -> np.ndarray:
    """Derive 1-based eight-step stage IDs (1..8) from the 40 ms phase clock and pair boundaries."""
    times = np.arange(len(phases), dtype=np.float64) * ev.PERIOD + ev.EPS
    pairs = np.searchsorted(boundaries, times, side="right").clip(0, len(boundaries) - 1) + 1
    is_pick = np.array([str(p) == "object_settle" or str(p).startswith("pick_") for p in phases], dtype=bool)
    return np.where(is_pick, 2 * pairs - 1, 2 * pairs).astype(np.int32)


def _verify_views(rollout: Path) -> dict[str, Any]:
    source = ev.read_json(ev.REFERENCE / "source.json")
    model = ev.mujoco.MjModel.from_xml_path(source["scene"])
    data = ev.mujoco.MjData(model)
    obj = model.body(source["stages"][0]["config"]["object_body"]).id
    ids = np.flatnonzero(model.geom_bodyid == obj)
    alpha = model.geom_rgba[ids, 3].copy()
    with np.load(rollout / "aligned_states.npz", allow_pickle=False) as saved:
        rows = {key: saved[key] for key in (*ev.STATE_FIELDS, "time_s", "dt_s")}
    with np.load(rollout / "model_queries.npz", allow_pickle=False) as queries:
        expected = dict(zip(queries["sample"], zip(queries["rgb_sha256"], queries["base_rgb_sha256"],
                                                   strict=True), strict=True))
    counts = []
    matched = 0
    with closing(ev.Renderer(model)) as wrist, closing(ev.Renderer(model, camera=None, width=WIDTH,
                                                                   height=HEIGHT)) as base:
        for i in range(len(rows["time_s"])):
            ev._restore(model, data, rows, i)
            image = wrist.render(data)
            if i in expected:
                if expected[i] != (hashlib.sha256(image).hexdigest(), hashlib.sha256(base.render(data)).hexdigest()):
                    raise ValueError(f"Independent dual-camera hash mismatch at row {i}")
                matched += 1
            model.geom_rgba[ids, 3] = 0
            try:
                hidden = wrist.render(data)
            finally:
                model.geom_rgba[ids, 3] = alpha
            counts.append(int(np.any(image != hidden, axis=2).sum()))
    if matched != len(expected) or not matched:
        raise ValueError("Missing query digests")
    first = next((i for i, n in enumerate(counts) if not n), None)
    return {"query_count": matched, "rgb_sha256_matches": matched, "base_rgb_sha256_matches": matched,
            "model_queries_sha256": ev.sha(rollout / "model_queries.npz"), "rows": len(counts),
            "rows_with_uav_pixels": sum(n > 0 for n in counts), "min_changed_pixels": min(counts),
            "max_changed_pixels": max(counts), "first_missing_row": first,
            "first_missing_s": None if first is None else float(rows["time_s"][first])}


def _verify_views_queries(rollout: Path) -> dict[str, Any]:
    """Replay only the recorded query rows to verify dual-camera SHA-256 digests without pixel masking."""
    source = ev.read_json(ev.REFERENCE / "source.json")
    model = ev.mujoco.MjModel.from_xml_path(source["scene"])
    data = ev.mujoco.MjData(model)
    with np.load(rollout / "aligned_states.npz", allow_pickle=False) as saved:
        rows = {key: saved[key] for key in (*ev.STATE_FIELDS, "time_s", "dt_s")}
    with np.load(rollout / "model_queries.npz", allow_pickle=False) as queries:
        expected = dict(zip(queries["sample"], zip(queries["rgb_sha256"], queries["base_rgb_sha256"],
                                                   strict=True), strict=True))
    matched = 0
    with closing(ev.Renderer(model)) as wrist, closing(ev.Renderer(model, camera=None, width=WIDTH,
                                                                   height=HEIGHT)) as base:
        for row_idx, digests in expected.items():
            ev._restore(model, data, rows, int(row_idx))
            got = (hashlib.sha256(wrist.render(data)).hexdigest(),
                   hashlib.sha256(base.render(data)).hexdigest())
            if digests != got:
                raise ValueError(f"Independent dual-camera hash mismatch at row {row_idx}")
            matched += 1
    if matched != len(expected) or not matched:
        raise ValueError("Missing query digests")
    return {
        "mode": "queries",
        "skipped_full_replay": True,
        "query_count": matched,
        "rgb_sha256_matches": matched,
        "base_rgb_sha256_matches": matched,
        "model_queries_sha256": ev.sha(rollout / "model_queries.npz"),
        "rows": None,
        "rows_with_uav_pixels": None,
        "min_changed_pixels": None,
        "max_changed_pixels": None,
        "first_missing_row": None,
        "first_missing_s": None,
    }


def _verify_views_online_only(rollout: Path, actor: ActorClient) -> dict[str, Any]:
    """Verify the persisted query archive against online actor receipts without MuJoCo re-rendering."""
    path = rollout / "model_queries.npz"
    with np.load(path, allow_pickle=False) as queries:
        rgb_digests = queries["rgb_sha256"]
        base_digests = queries["base_rgb_sha256"]
    expected = len(actor.hashes)
    if not expected or len(rgb_digests) != expected or len(base_digests) != expected:
        raise ValueError("Online actor query count mismatch")
    wrist, base = zip(*actor.hashes, strict=True)
    if not np.array_equal(rgb_digests, wrist) or not np.array_equal(base_digests, base):
        raise ValueError("Persisted query archive digests differ from online actor receipts")
    return {
        "mode": "none",
        "skipped_full_replay": True,
        "query_count": expected,
        "rgb_sha256_matches": expected,
        "base_rgb_sha256_matches": expected,
        "model_queries_sha256": ev.sha(path),
        "rows": None,
        "rows_with_uav_pixels": None,
        "min_changed_pixels": None,
        "max_changed_pixels": None,
        "first_missing_row": None,
        "first_missing_s": None,
    }


def verify_views_by_mode(rollout: Path, actor: ActorClient, verify_mode: str) -> dict[str, Any]:
    """Dispatch dual-camera verification according to `verify_mode` (`full`, `queries`, or `none`)."""
    if verify_mode == "full":
        views = _verify_views(rollout)
        views.setdefault("mode", "full")
        views.setdefault("skipped_full_replay", False)
        return views
    if verify_mode == "queries":
        return _verify_views_queries(rollout)
    if verify_mode == "none":
        return _verify_views_online_only(rollout, actor)
    raise ValueError(f"Unsupported verify_mode: {verify_mode}")


def serve_pytest_smoke(job: str, host: str = os.environ.get("PI05_REMOTE_HOST", "gpu-server")) -> None:
    """Wait for one Dell pytest request, execute a fresh Mac rollout and publish its evidence.

    Args:
        job: Unique 32-digit lowercase hex job ID shared with the Dell pytest process.
    """
    if not re.fullmatch("[a-f0-9]{32}", job):
        raise ValueError("Invalid smoke job ID")
    local = ROOT / "tmp" / f"pytest-smoke-{job}"
    remote = DELL / "tmp" / local.name
    env = f"export CUDA_VISIBLE_DEVICES='' TMPDIR={DELL}/tmp; "
    wait = (f"for i in $(seq 1 180); do test -f {remote}/request && exit 0; "
            "sleep 1; done; exit 1")
    subprocess.run(["ssh", "-T", host, env + wait], check=True)
    subprocess.run([sys.executable, "-Bu", __file__, "--dummy", "--output", str(local)], check=True)
    subprocess.run(["rsync", "-a", "--rsync-path", env + "rsync", str(local) + "/",
                    f"{host}:{remote}/"], check=True)
    subprocess.run(["ssh", "-T", host, env + f"touch {remote}/ready"], check=True)


def run_case_with_actor(
    output: Path,
    case: str,
    actor: ActorClient,
    *,
    registration: Path | None,
    prefix: int | None,
    stop_after_pair: int,
    max_seconds: float | None,
    base_seed: int,
    noise_avg: int,
    commit: int,
    verify_mode: str = "full",
) -> dict[str, Any]:
    """Execute one closed-loop rollout on an active `ActorClient`, verify views, and write `REPORT.json`."""
    rollout = output / "rollout"
    ev.eight_step.install_guard()
    with _cameras(actor):
        trial, terminal = ev._run_protected(rollout, case, actor, registration, prefix)
    _archive(rollout, trial, actor)
    report = ev._report(
        output,
        trial,
        actor.receipt,
        stop_after_pair,
        max_seconds,
        base_seed,
        noise_avg,
        terminal,
    )
    views = verify_views_by_mode(rollout, actor, verify_mode)
    report.update(
        schema="pi05-track3-dualcam-closedloop-v1",
        track=3,
        commit=commit,
        mujoco_version=ev.mujoco.__version__,
        dualcam_verification=views,
        wrist_visibility={
            k: views[k]
            for k in (
                "rows",
                "rows_with_uav_pixels",
                "min_changed_pixels",
                "max_changed_pixels",
                "first_missing_row",
                "first_missing_s",
            )
        },
    )
    _json(output / "REPORT.json", report)
    LOGGER.info("Verified (%s) %d paired queries; report at %s", verify_mode, views["query_count"], output)
    return report


def main() -> None:
    """Run the registered closed loop, verify every query and write the unchanged three tiers."""
    if len(sys.argv) == 3 and sys.argv[1] == "--serve-pytest-smoke":
        serve_pytest_smoke(sys.argv[2])
        return
    parser = argparse.ArgumentParser(description=__doc__, epilog="For Dell pytest use --serve-pytest-smoke JOB.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dummy", action="store_true")
    mode.add_argument("--export")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case", choices=["train_131_000", "dev_131_001"], default="train_131_000")
    parser.add_argument("--weights", choices=["raw", "ema"], default="raw")
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--noise-avg", type=int, default=1)
    parser.add_argument("--commit", type=int, choices=range(1, ev.COMMIT + 1), default=ev.COMMIT,
                        help="Execute this many 40 ms action slots per query (default: 8)")
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--stop-after-pair", type=int, choices=[1, 2, 3, 4], default=1)
    parser.add_argument("--host", default=os.environ.get("PI05_REMOTE_HOST", "gpu-server"))
    parser.add_argument("--actor-timeout", type=float, default=600)
    parser.add_argument("--actor-device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--cuda-visible-device", choices=["0", "1", "2", "3"])
    parser.add_argument("--expected-sha256")
    parser.add_argument("--verify-mode", choices=["full", "queries", "none"], default="full",
                        help="Dual-camera post-rollout verification level (default: full)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.dummy:
        if args.output is None:
            args.output = ROOT / "gate2a/dummy-smoke"
            if args.output.exists():
                args.output = args.output.with_name("dummy-smoke-" + uuid4().hex)
        args.max_seconds = 0.4 if args.max_seconds is None else args.max_seconds
    if (args.output is None or not args.output.resolve().is_relative_to(ROOT)
            or (args.actor_device == "cpu") != (args.cuda_visible_device is None)
            or (args.dummy and args.actor_device != "cpu")
            or (args.max_seconds is not None and not 0 < args.max_seconds < math.inf)
            or args.noise_avg < 1 or not 0 < args.actor_timeout < math.inf):
        parser.error("Invalid Track 3 output, device or rollout bounds")
    args.output.mkdir(parents=True, exist_ok=False)
    phases, _slots, boundaries = ev._phase_clock()
    steps = _step_clock(phases, boundaries)
    prefix = math.ceil((boundaries[args.stop_after_pair - 1] - ev.EPS) / ev.PERIOD)
    if args.max_seconds is not None:
        prefix = min(prefix, math.floor((args.max_seconds + ev.EPS) / ev.PERIOD))
    registration = ev.DEVELOPMENT if args.case == "dev_131_001" else None
    with (args.output / "actor.log").open("wb") as log, _connection(args, phases, log, steps=steps) as actor:
        if args.expected_sha256 and args.expected_sha256 != actor.checkpoint_identity:
            raise ValueError("Unexpected actor checkpoint")
        run_case_with_actor(
            args.output,
            args.case,
            actor,
            registration=registration,
            prefix=prefix,
            stop_after_pair=args.stop_after_pair,
            max_seconds=args.max_seconds,
            base_seed=args.base_seed,
            noise_avg=args.noise_avg,
            commit=args.commit,
            verify_mode=args.verify_mode,
        )


if __name__ == "__main__":
    main()

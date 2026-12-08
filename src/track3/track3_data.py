"""Sealed Step 1–2 Plan B windows with a verified second RGB observation."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import sys
for _p in (str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'plan_b')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from types import ModuleType

from export_dualcam_sidecar import (EPISODE, HEIGHT, NAME, ROOT, ROWS, WIDTH, array_sha, file_sha,
                                    sealed_prefix, sidecar_filename, sidecar_manifest_filename)
import numpy as np

sys.dont_write_bytecode = True
TRACK1 = Path(__file__).resolve().parents[1] / "plan_b"
sys.path.append(str(TRACK1))
from plan_b_data import (DATASET_ROOT, RANDOM_SEED, SETTLE, SETTLE_CAP, PlanBDataset, SampleRef,
                         Window as WristWindow, compute_train_quantile_stats,
                         make_balanced_schedule as plan_b_schedule)

STATE_NOISE_STD = 0.012
STAGES = (1, 2)
ALL_STAGES_FULL = tuple(range(1, 9))
FOCUS_WEIGHTS = dict.fromkeys(("pick_pregrasp", "pick_descend", "pick_close", "pick_close_force",
                               "pick_lift", "place_approach", "place_lower", "release"), 2.0)


def reference_module(name: str) -> ModuleType:
    """Load a private instance of a read-only Track 1 entry point.

    Args:
        name: Reference module filename without the extension.

    Returns:
        A module with separate globals for Track 3 dependency injection.
    """
    alias = f"_track3_reference_{name}"
    if alias not in sys.modules:
        spec = importlib.util.spec_from_file_location(alias, TRACK1 / f"{name}.py")
        if spec is None or spec.loader is None:
            raise ImportError(name)
        module = importlib.util.module_from_spec(spec)
        sys.modules[alias] = module
        spec.loader.exec_module(module)
    return sys.modules[alias]


@dataclass(frozen=True, slots=True)
class Window(WristWindow):
    """Plan B training window with the row-matched panorama."""
    base_rgb: np.ndarray

    @property
    def wrist_rgb(self) -> np.ndarray:
        """Return the wrist observation from the sealed episode."""
        return self.rgb


class Track3Dataset(PlanBDataset):
    """Read registered dual-camera episodes within verified sidecar coverage."""

    def __init__(self, episodes: Sequence[str] | None = None, stages: Sequence[int] | None = None,
                 *, root: Path = DATASET_ROOT, state_noise_std: float = STATE_NOISE_STD,
                 prompts: Mapping[str, str] | None = None, seed: int = RANDOM_SEED,
                 sidecar_dir: Path | None = None) -> None:
        selected = tuple(sorted(STAGES if stages is None else set(stages)))
        chosen = tuple((EPISODE,) if episodes is None else episodes)
        if not chosen or not selected or not set(selected) <= set(ALL_STAGES_FULL):
            raise ValueError("Invalid episode or stage selection for Track3Dataset")
        full8 = not (set(selected) <= set(STAGES))
        if sidecar_dir is None:
            sidecar_dir = ROOT / ("data_full80" if full8 else "data")
        self.manifests: dict[str, dict] = {}
        self.manifest_sha256s: dict[str, str] = {}
        self.base_rgbs: dict[str, np.ndarray] = {}
        for name in chosen:
            if full8:
                mpath = sidecar_dir / f"{name}_full8_manifest.json"
                expected_file = f"{name}_full8_base_rgb.npy"
            else:
                mpath = sidecar_dir / sidecar_manifest_filename(name)
                if not mpath.exists() and name == EPISODE:
                    mpath = sidecar_dir / "sidecar_manifest.json"
                expected_file = sidecar_filename(name)
            if not mpath.exists():
                raise ValueError(f"Missing dual-camera sidecar manifest for {name}: {mpath}")
            manifest = json.loads(mpath.read_text())
            path = sidecar_dir / expected_file
            row_count = int(manifest["rows"])
            if (manifest["episode"] != name or manifest["camera"] is not None
                    or row_count <= 0 or manifest["row_start"] != 0
                    or manifest["row_stop_exclusive"] != row_count
                    or manifest["base_rgb_file"] != expected_file
                    or (not full8 and file_sha(path) != manifest["base_rgb_sha256"])):
                raise ValueError(f"Invalid sidecar identity, coverage or digest for {name}")
            if full8 and not path.exists():
                raise ValueError(f"Missing full8 base_rgb array for {name}: {path}")
            self.manifests[name] = manifest
            self.manifest_sha256s[name] = file_sha(mpath)
            self.base_rgbs[name] = np.load(path, allow_pickle=False, mmap_mode="r")
        first = chosen[0]
        self.manifest = self.manifests[first]
        self.manifest_sha256 = self.manifest_sha256s[first]
        self.base_rgb = self.base_rgbs[first]
        super().__init__(chosen, selected, root=root, state_noise_std=state_noise_std,
                         prompts=prompts, seed=seed, rgb_cache=ROOT / "tmp/wrist")
        for name in chosen:
            ep = self._episodes[name]
            manifest = self.manifests[name]
            row_count = int(manifest["rows"])
            base = self.base_rgbs[name]
            if base.shape != (row_count, HEIGHT, WIDTH, 3) or base.dtype != np.uint8:
                raise ValueError(f"Invalid sidecar shape/dtype for {name}: {base.shape}, {base.dtype}")
            if full8:
                if (len(ep.state) != row_count or not len(ep.rows) or ep.rows[-1] >= row_count
                        or not manifest["alignment"].get("time_exact")):
                    raise ValueError(f"Full8 sidecar alignment mismatch for {name}")
                # Leave ep.rgb=None so PlanBDataset._rgb(ep) streams via disk-backed mmap_mode='r'.
            else:
                if (not len(ep.rows) or ep.rows[-1] >= row_count
                        or not np.array_equal(np.flatnonzero(np.isin(ep.steps, STAGES)), np.arange(row_count))):
                    raise ValueError(f"Sidecar cannot cover selected sealed row addresses for {name}")
                prefix = sealed_prefix(ep.path, rows=row_count)
                for key, proof in (("time_s", "sealed_time_sha256"), ("state", "sealed_state_sha256"),
                                   ("rgb", "sealed_wrist_sha256")):
                    if array_sha(prefix[key]) != manifest["alignment"][proof]:
                        raise ValueError(f"Different sealed episode observations for {name}: {key}")
                ep.rgb = prefix["rgb"]

    def window(self, episode: str, row: int, *, training: bool = False,
               rng: np.random.Generator | None = None) -> Window:
        """Return both cameras with inherited Plan B target encoding and augmentation.

        Args:
            episode: Admitted episode name.
            row: Absolute sealed observation index.
            training: Apply noise to the observed arm and subtract it from targets.
            rng: Optional per-rank noise generator.

        Returns:
            A dual-camera window at the same observed state and time.
        """
        wrist = super().window(episode, row, training=training, rng=rng)
        step_key = f"step_{wrist.ref.source_step}"
        task = self.prompts[step_key] if (step_key in self.prompts and wrist.ref.phase not in self.prompts) else wrist.task
        return Window(wrist.ref, wrist.rgb, wrist.raw_state, wrist.state, wrist.abs_action,
                      wrist.action, wrist.action_mask, task, wrist.time_s, self.base_rgbs[episode][row])


def _sample_pool(refs: Sequence[SampleRef], size: int, seed: int,
                 weights: Mapping[str, float]) -> list[SampleRef]:
    pools: dict[str, list[SampleRef]] = {}
    for ref in refs:
        pools.setdefault(ref.phase, []).append(ref)
    settle = pools.pop(SETTLE, [])
    phases = sorted(pools)
    zero = [ref for ref in settle if ref.row == 0]
    rng = np.random.default_rng(seed)
    settle_count = int(size * SETTLE_CAP) if settle else 0
    if not phases or size - settle_count < len(phases) or (settle and not settle_count):
        raise ValueError("schedule too short to cover all phases while capping settle at 5%")
    weight_array = np.array([weights.get(name, 1.0) for name in phases], dtype=float)
    if not np.isfinite(weight_array).all() or np.any(weight_array <= 0):
        raise ValueError("phase weights must be finite and positive")
    shares = (size - settle_count - len(phases)) * weight_array / weight_array.sum()
    counts = np.floor(shares).astype(int) + 1
    remainder = size - settle_count - int(counts.sum())
    counts[np.argsort(-(shares % 1), kind="stable")[:remainder]] += 1
    schedule = zero[:settle_count]
    if len(schedule) < settle_count:
        picks = rng.choice(len(settle), size=settle_count - len(schedule),
                           replace=settle_count - len(schedule) > len(settle))
        schedule.extend(settle[i] for i in picks)
    for phase, count in zip(phases, counts, strict=True):
        pool = pools[phase]
        cycles, rest = divmod(int(count), len(pool))
        for _ in range(cycles):
            schedule.extend(pool[i] for i in rng.permutation(len(pool)))
        schedule.extend(pool[i] for i in rng.choice(len(pool), size=rest, replace=False))
    return schedule


def make_balanced_schedule(dataset: Track3Dataset, size: int, *, seed: int = RANDOM_SEED,
                           phase_weights: Mapping[str, float] | None = None) -> list[SampleRef]:
    """Sample balanced windows across active pairs and phases with settle capped at 5%."""
    merged = FOCUS_WEIGHTS | dict(phase_weights or {})
    if set(dataset.stages) <= set(STAGES):
        return plan_b_schedule(dataset, size, seed=seed, phase_weights=merged)
    by_pair: dict[int, list[SampleRef]] = {}
    for ref in dataset.references():
        pair = (ref.source_step - 1) // 2 + 1
        by_pair.setdefault(pair, []).append(ref)
    pairs = sorted(by_pair)
    if size < 32 * len(pairs):
        return plan_b_schedule(dataset, size, seed=seed, phase_weights=merged)
    base, rem = divmod(size, len(pairs))
    schedule: list[SampleRef] = []
    for idx, pair in enumerate(pairs):
        target = base + (1 if idx < rem else 0)
        schedule.extend(_sample_pool(by_pair[pair], target, seed + pair, merged))
    np.random.default_rng(seed).shuffle(schedule)
    return schedule

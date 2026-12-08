"""Read sealed π0.5 demonstrations and assemble Plan B training windows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np
from numpy.typing import NDArray

ROOT = Path(os.environ.get("PI05_PLAN_B_ROOT", str(Path(__file__).resolve().parents[2] / "workspace/plan_b")))
DATASET_ROOT = Path(os.environ.get("PI05_DATASET_ROOT", str(Path(__file__).resolve().parents[2] / "data/final80-v1")))
RGB_CACHE = ROOT / "tmp" / "wrist"
BASE_DIR = Path(os.environ.get("PI05_BASE_CKPT", str(Path(__file__).resolve().parents[2] / "checkpoints/pi05_base")))
RANDOM_SEED = 42
HORIZON = 50
EXECUTION_STEPS = 8
STATE_DIM = 20
ACTION_DIM = 10
ARM_DIM = 6
SPREAD = 9
SPREAD_ZERO_ATOL = 1e-6
ALL_STAGES = tuple(range(1, 9))
PAIR_PROMPTS = (
    "pick uav from agv and place onto curving station",
    "pick tray from agv and place onto conveyor",
    "pick uav from curving station and place onto assembly station",
    "pick uav from assembly station and place into tray on conveyor",
)
FULL_PROMPT = (
    "move uav from agv to curving station, move tray from agv to conveyor, "
    "move uav from curving station to assembly station, then place uav into tray on conveyor"
)
PROBE_PHASES = (
    "object_settle", "pick_open_source", "pick_pregrasp", "pick_descend",
    "pick_close", "pick_close_force", "pick_lift", "transport", "place_lower", "release",
)
FOCUS_PHASE_WEIGHTS = {
    "pick_pregrasp": 2.0,
    "pick_descend": 2.0,
    "pick_close": 2.0,
    "pick_close_force": 2.0,
    "pick_lift": 2.0,
}
SETTLE = "object_settle"
SETTLE_CAP = 0.05
Float = NDArray[np.float32]
Bool = NDArray[np.bool_]
Int = NDArray[np.int64]
Stats = dict[str, dict[str, list[float]]]


@dataclass(frozen=True, slots=True)
class SampleRef:
    """An addressable observation row in a sealed episode."""

    episode: str
    row: int
    source_step: int
    phase: str


@dataclass(frozen=True, slots=True)
class Window:
    """A wrist observation and its masked physical and model-space targets."""

    ref: SampleRef
    rgb: NDArray[np.uint8]
    raw_state: Float
    state: Float
    abs_action: Float
    action: Float
    action_mask: Bool
    task: str
    time_s: float

    @property
    def action_is_pad(self) -> Bool:
        """Return a mask that is true at unsupervised action slots."""
        return ~self.action_mask


@dataclass(slots=True)
class _Episode:
    path: Path
    state: Float
    endpoint: Float
    phases: NDArray[np.str_]
    steps: Int
    time_s: NDArray[np.float64]
    rows: Int
    stop: Int
    rgb: NDArray[np.uint8] | None = None


def instruction_for(stages: Sequence[int], prompts: Mapping[str, str] | None = None,
                    phase: str | None = None) -> str:
    """Resolve the instruction for a trained scope and optional phase.

    Args:
        stages: Selected source steps.
        prompts: Optional phase-to-text mapping with an optional default.
        phase: Current phase if phase instructions are enabled.

    Returns:
        Instruction text for the shared policy tokenizer.
    """
    pairs = {(stage - 1) // 2 for stage in stages}
    default = PAIR_PROMPTS[next(iter(pairs))] if len(pairs) == 1 else FULL_PROMPT
    return (prompts or {}).get(phase or "", (prompts or {}).get("default", default))


def encode_actions(abs_action: Float, state: Float, valid: Bool) -> Float:
    """Encode arm deltas in radians and copy absolute hand targets.

    Args:
        abs_action: Physical endpoint targets for a padded action window.
        state: Current observation, including any arm-position augmentation.
        valid: True where the physical endpoint is supervised.

    Returns:
        Encoded actions with zero padding and spread.
    """
    encoded = np.zeros_like(abs_action)
    encoded[valid] = abs_action[valid]
    encoded[valid, :ARM_DIM] -= state[:ARM_DIM]
    encoded[:, SPREAD] = 0
    return encoded


class PlanBDataset:
    """Expose valid 50-slot windows restricted to consecutive selected rows."""

    def __init__(self, episodes: Sequence[str] | None = None,
                 stages: Sequence[int] | None = None, *,
                 root: Path = DATASET_ROOT, state_noise_std: float = 0.0,
                 prompts: Mapping[str, str] | None = None,
                 seed: int = RANDOM_SEED, rgb_cache: Path = RGB_CACHE) -> None:
        self.stages = tuple(sorted(ALL_STAGES if stages is None else set(stages)))
        if not self.stages or not set(self.stages) <= set(ALL_STAGES):
            raise ValueError("stages must select at least one source step in 1..8")
        if not np.isfinite(state_noise_std) or state_noise_std < 0:
            raise ValueError("state_noise_std must be finite and nonnegative")
        records = json.loads((root / "dataset_manifest.json").read_text())["episode_records"]
        admitted = {entry["episode"]: entry for entry in records if entry["split"] == "train"}
        self.episodes = tuple(admitted if episodes is None else episodes)
        if not self.episodes or len(set(self.episodes)) != len(self.episodes):
            raise ValueError("select at least one episode without duplicates")
        if not set(self.episodes) <= admitted.keys():
            raise ValueError("episodes must be in the admitted training split")
        self.state_noise_std = state_noise_std
        if prompts and any(not isinstance(text, str) or not text.strip() for text in prompts.values()):
            raise ValueError("prompt overrides must be nonempty strings")
        self.prompts = dict(prompts or {})
        self.rgb_cache = rgb_cache
        self._rng = np.random.default_rng(seed)
        self._episodes = {
            name: self._read_episode(root / name / "data.npz", admitted[name]["rows"])
            for name in self.episodes
        }
        self._offsets = np.cumsum([0, *(len(ep.rows) for ep in self._episodes.values())])

    def _read_episode(self, path: Path, count: int) -> _Episode:
        with np.load(path, allow_pickle=False) as data:
            state = data["state"]
            endpoint = data["action"][:, 0].copy()
            mask = data["action_mask"][:, 0]
            control = data["control_index"][:, 0]
            phases, steps, times = (data[key] for key in ("phase", "source_step", "time_s"))
        index = np.arange(count, dtype=np.int64)
        if (state.shape != (count, STATE_DIM) or endpoint.shape != (count, ACTION_DIM)
                or not np.array_equal(control[mask], index[mask])
                or np.any(np.abs(endpoint[mask, SPREAD]) > SPREAD_ZERO_ATOL)):
            raise ValueError(f"invalid aligned state/action contract: {path}")
        if not np.isfinite(state).all() or not np.isfinite(endpoint[mask]).all():
            raise ValueError(f"nonfinite state/action: {path}")
        endpoint[:, SPREAD] = 0.0
        selected = np.isin(steps, self.stages) & mask
        stop = np.minimum.accumulate(np.where(selected, count, index)[::-1])[::-1].copy()
        rows = index[selected]
        return _Episode(path, state, endpoint, phases, steps, times, rows, stop)

    def _rgb(self, ep: _Episode) -> NDArray[np.uint8]:
        if ep.rgb is None:
            self.rgb_cache.mkdir(parents=True, exist_ok=True)
            stat = ep.path.stat()
            identity = (ep.path.resolve(), stat.st_size, stat.st_mtime_ns)
            key = hashlib.sha256(repr(identity).encode()).hexdigest()
            cache = self.rgb_cache / f"{key}.npy"
            with cache.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not cache.exists():
                    with tempfile.NamedTemporaryFile(dir=self.rgb_cache, suffix=".partial",
                                                     delete=False) as temporary:
                        pending = Path(temporary.name)
                        try:
                            with zipfile.ZipFile(ep.path) as archive, archive.open("rgb.npy") as source:
                                shutil.copyfileobj(source, temporary, length=4 << 20)
                            temporary.close()
                            pending.replace(cache)
                        finally:
                            pending.unlink(missing_ok=True)
            ep.rgb = np.load(cache, mmap_mode="r", allow_pickle=False)
            if (len(ep.rgb) != len(ep.state) or ep.rgb.ndim != 4
                    or ep.rgb.shape[-1] != 3 or ep.rgb.dtype != np.uint8):
                raise ValueError(f"invalid wrist array: {ep.path}")
        return ep.rgb

    def __len__(self) -> int:
        return int(self._offsets[-1])

    def __getitem__(self, idx: int) -> Window:
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        episode_index = int(np.searchsorted(self._offsets, idx, side="right") - 1)
        name = self.episodes[episode_index]
        row = int(self._episodes[name].rows[idx - self._offsets[episode_index]])
        return self.window(name, row, training=True)

    def references(self) -> list[SampleRef]:
        """List eligible observation rows without reading RGB."""
        return [
            SampleRef(name, int(row), int(ep.steps[row]), str(ep.phases[row]))
            for name, ep in self._episodes.items() for row in ep.rows
        ]

    def window(self, episode: str, row: int, *, training: bool = False,
               rng: np.random.Generator | None = None) -> Window:
        """Read a 50-slot window from one continuous selected segment.

        Args:
            episode: Admitted episode identifier.
            row: Aligned observation row in the episode.
            training: Whether to apply configured observation noise.
            rng: Optional caller-owned generator for per-rank augmentation.

        Returns:
            The observation and paired encoded and physical targets.

        Raises:
            ValueError: The row is outside a selected valid segment.
        """
        ep = self._episodes[episode]
        if not 0 <= row < len(ep.state) or row == ep.stop[row]:
            raise ValueError(f"row is outside selected valid segments: {episode}/{row}")
        count = min(HORIZON, int(ep.stop[row]) - row)
        valid = np.arange(HORIZON) < count
        absolute = np.zeros((HORIZON, ACTION_DIM), dtype=np.float32)
        absolute[:count] = ep.endpoint[row:row + count]
        raw = ep.state[row].copy()
        state = raw.copy()
        if training and self.state_noise_std > 0:
            generator = self._rng if rng is None else rng
            state[:ARM_DIM] += generator.normal(0, self.state_noise_std, size=ARM_DIM)
        phase = str(ep.phases[row])
        ref = SampleRef(episode, row, int(ep.steps[row]), phase)
        return Window(ref, self._rgb(ep)[row].copy(), raw, state, absolute,
                      encode_actions(absolute, state, valid), valid,
                      instruction_for(self.stages, self.prompts, phase), float(ep.time_s[row]))


def make_balanced_schedule(dataset: PlanBDataset, size: int, *, seed: int = RANDOM_SEED,
                           phase_weights: Mapping[str, float] | None = None) -> list[SampleRef]:
    """Allocate a sample schedule with phase coverage and at most 5% settle rows.

    Args:
        dataset: Selected training observations.
        size: Total number of micro-batch sample slots across all ranks.
        seed: Generator seed shared by the ranks.
        phase_weights: Optional overrides for non-settle phase weighting.

    Returns:
        Shuffled sample references with row zero retained when selected.
    """
    pools: dict[str, list[SampleRef]] = {}
    for ref in dataset.references():
        pools.setdefault(ref.phase, []).append(ref)
    settle = pools.pop(SETTLE, [])
    phases = sorted(pools)
    zero = [ref for ref in settle if ref.row == 0]
    rng = np.random.default_rng(seed)
    settle_count = int(size * SETTLE_CAP) if settle else 0
    if not phases or size - settle_count < len(phases) or (settle and not settle_count):
        raise ValueError("schedule too short to cover all phases while capping settle at 5%")
    weights = FOCUS_PHASE_WEIGHTS | dict(phase_weights or {})
    weight_array = np.array([weights.get(name, 1.0) for name in phases], dtype=float)
    if not np.isfinite(weight_array).all() or np.any(weight_array <= 0):
        raise ValueError("phase weights must be finite and positive")
    shares = (size - settle_count - len(phases)) * weight_array / weight_array.sum()
    counts = np.floor(shares).astype(int) + 1
    remainder = size - settle_count - int(counts.sum())
    counts[np.argsort(-(shares % 1), kind="stable")[:remainder]] += 1

    # Keep row zero for every selected episode when the settle budget permits.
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
    rng.shuffle(schedule)
    return schedule


def _quantiles(values: Float) -> dict[str, list[float]]:
    q01, q99 = np.empty(values.shape[1]), np.empty(values.shape[1])
    for col in range(values.shape[1]):
        samples = values[:, col]
        lo, hi = np.quantile(samples, (0.01, 0.99))
        if hi - lo < 1e-4:
            center = samples.mean(dtype=np.float64)
            lo, hi = center - 5e-4, center + 5e-4
        q01[col], q99[col] = lo, hi
    q01[SPREAD], q99[SPREAD] = 0.0, 1.0
    return {"q01": q01.tolist(), "q99": q99.tolist()}


def compute_train_quantile_stats(dataset: PlanBDataset) -> Stats:
    """Compute clean-state and valid-target quantiles from a selected training split.

    Args:
        dataset: Selected training episodes and source steps.

    Returns:
        Per-channel q01 and q99 with safe widths for nearly constant channels.
    """
    episodes = dataset._episodes.values()
    total = sum(int(np.minimum(HORIZON, ep.stop[ep.rows] - ep.rows).sum()) for ep in episodes)
    if not total:
        raise ValueError("no valid training targets for statistics")
    # Channel-major storage keeps per-channel quantile working sets small.
    actions = np.empty((ACTION_DIM, total), dtype=np.float32)
    states = np.concatenate([ep.state[ep.rows] for ep in episodes])
    cursor = 0
    slots = np.arange(HORIZON)
    for ep in episodes:
        for batch in np.array_split(ep.rows, max(1, (len(ep.rows) + 4095) // 4096)):
            future = batch[:, None] + slots
            row_idx, col_idx = np.nonzero(future < ep.stop[batch, None])
            targets = ep.endpoint[future[row_idx, col_idx]].copy()
            targets[:, :ARM_DIM] -= ep.state[batch[row_idx], :ARM_DIM]
            actions[:, cursor:cursor + len(targets)] = targets.T
            cursor += len(targets)
    return {"observation.state": _quantiles(states), "action": _quantiles(actions.T)}

"""CPU unit tests for P1 training fixes: pair prompts, per-sample dropout, and visual aug."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
for _sub in (ROOT_DIR / "src/track3", ROOT_DIR / "src/plan_b"):
    if str(_sub) not in sys.path:
        sys.path.insert(0, str(_sub))
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from eval_track3_actor_v2 import resolve_prompt  # noqa: E402
from train_track3_full_fast import (  # noqa: E402
    SampleRef,
    _sample_trimmed_pool,
    augment_training_rgb,
    install_base_cam_slot_dropout,
    make_trimmed_schedule,
    parse_pair_weights,
    resolve_step_phase_prompt,
    sample_base_cam_dropout_mask,
)


def test_pair_prompts_mapping_and_fallback() -> None:
    """Verify both trainer and actor resolve Pair 1..4 clock-free prompts identically."""
    prompts = json.loads((ROOT_DIR / "configs" / "pair_prompts.json").read_text())
    expected = {
        (1, 2): "pick uav from agv and place onto curving station",
        (3, 4): "pick tray from agv and place onto conveyor",
        (5, 6): "pick uav from curving station and place onto assembly station",
        (7, 8): "pick uav from assembly station and place into tray on conveyor",
    }
    pair_only = {k: v for k, v in prompts.items() if k.startswith("pair_") or k == "default"}
    for steps, text in expected.items():
        for s in steps:
            assert prompts[f"step_{s}"] == text
            assert resolve_step_phase_prompt(prompts, s, "pick_lift", "fallback") == text
            assert resolve_step_phase_prompt(pair_only, s, "place_lower", "fallback") == text
            cfg = {"stages": [1, 2, 3, 4, 5, 6, 7, 8], "prompts": pair_only}
            assert resolve_prompt(cfg, "pick_lift", s) == text
            assert resolve_prompt(cfg, "place_lower", s) == text


def test_per_sample_base_cam_dropout_independence_and_slot_masking() -> None:
    """Verify dropout operates independently per sample and preserves kept rows."""
    rng = np.random.default_rng(123)
    draws = np.stack([sample_base_cam_dropout_mask(2, 0.30, rng) for _ in range(2000)], axis=0)
    rates = draws.mean(axis=0)
    assert np.all((rates > 0.25) & (rates < 0.35)), f"unexpected dropout rates: {rates}"
    # Both columns cannot always match; ~2 * 0.3 * 0.7 = 42% should differ within micro-batch
    mixed_rate = float(np.mean(draws[:, 0] != draws[:, 1]))
    assert 0.35 < mixed_rate < 0.50, f"micro-batch samples appear coupled: {mixed_rate}"

    class _FakePolicy:
        def _preprocess_images(self, batch):
            img0 = batch["base"].clone()
            img1 = batch["wrist"].clone()
            b = img0.shape[0]
            return [img0, img1], [torch.ones(b, dtype=torch.bool), torch.ones(b, dtype=torch.bool)]

    policy = _FakePolicy()
    install_base_cam_slot_dropout(policy)  # type: ignore[arg-type]
    batch = {
        "base": torch.full((2, 3, 8, 8), 0.5, dtype=torch.float32),
        "wrist": torch.full((2, 3, 8, 8), 0.25, dtype=torch.float32),
        "_drop_base_cam": torch.tensor([True, False], dtype=torch.bool),
    }
    images, masks = policy._preprocess_images(batch)
    assert torch.all(images[0][0] == -1.0) and not bool(masks[0][0])
    assert torch.all(images[0][1] == 0.5) and bool(masks[0][1])
    assert torch.all(images[1] == 0.25) and bool(masks[1].all())


def test_augment_training_rgb_bounds_and_per_sample_independence() -> None:
    """Verify lightweight visual augmentation keeps uint8 shape and varies per sample."""
    rng = np.random.default_rng(42)
    base = np.full((2, 144, 192, 3), 120, dtype=np.uint8)
    base[:, 30:90, 40:140, 0] = 200
    aug = augment_training_rgb(base, rng)
    assert aug.shape == base.shape and aug.dtype == np.uint8
    assert not np.array_equal(aug[0], base[0])
    assert not np.array_equal(aug[0], aug[1])
    mean_diff = float(np.abs(aug.astype(np.float32) - base.astype(np.float32)).mean())
    assert 0.5 < mean_diff < 40.0, f"unexpected augmentation magnitude: {mean_diff}"


def test_transport_horizon50_trim_and_pair_weights() -> None:
    """Verify slow-ramp transport retention over HORIZON=50 and weighted pair allocation."""
    from types import SimpleNamespace

    # 80 transport frames: first 60 ramp at 0.01 deg/slot (0.08 deg/8 slots < 0.15, but 0.50 deg/50 slots >= 0.15);
    # last 20 frames sit completely flat (trimmed). Add pairs 1..4 so weighted pair sampling triggers.
    n_t = 80
    total = n_t + 30 * 3
    state = np.zeros((total, 20), dtype=np.float32)
    state[:60, 0] = np.arange(60, dtype=np.float32) * np.deg2rad(0.01)
    state[60:n_t, 0] = state[59, 0]
    for p_idx in range(3):
        off = n_t + p_idx * 30
        state[off:off + 30, 0] = np.arange(30, dtype=np.float32) * np.deg2rad(0.2)

    phases = np.array(["transport"] * n_t + ["pick_pregrasp"] * 90)
    steps = np.array([7] * n_t + [1] * 30 + [3] * 30 + [5] * 30, dtype=np.int64)
    stop = np.full(total, total, dtype=np.int64)
    ep = SimpleNamespace(state=state, stop=stop, phases=phases, steps=steps, rows=np.arange(total))
    ds = SimpleNamespace(episodes=["ep0"], _episodes={"ep0": ep})

    pw = parse_pair_weights("1.0,1.5,2.5,2.5")
    assert pw == {1: 1.0, 2: 1.5, 3: 2.5, 4: 2.5}
    sched, stats = make_trimmed_schedule(
        ds, 300, seed=7, pair_weights=pw, horizon_slots=8,  # type: ignore[arg-type]
    )
    assert len(sched) == 300
    # Slow-ramp onset (rows 0..10) must be kept even though 8-slot delta is 0.08 deg < 0.15 deg
    assert stats["transport"][1] >= 46
    pair_counts = {p: sum(1 for r in sched if (r.source_step - 1) // 2 + 1 == p) for p in (1, 2, 3, 4)}
    assert pair_counts == {1: 40, 2: 60, 3: 100, 4: 100}


def test_pick_close_force_strict_horizon8_trim_and_final_settle_cap() -> None:
    """Verify pick_close_force trims static commit-8 plateaus while keeping 8-slot transitions and capping final_settle."""
    from types import SimpleNamespace

    state = np.zeros((130, 20), dtype=np.float32)
    # 70 frames static pick_close_force followed by 40 frames pick_lift (0.2 deg/step), then 20 final_settle
    state[70:110, 0] = (np.arange(40, dtype=np.float32) + 1.0) * np.deg2rad(0.2)
    state[110:130, 0] = state[109, 0]
    phases = np.array(["pick_close_force"] * 70 + ["pick_lift"] * 40 + ["final_settle"] * 20)
    steps = np.array([1] * 110 + [2] * 20, dtype=np.int64)
    stop = np.full(130, 130, dtype=np.int64)
    ep = SimpleNamespace(state=state, stop=stop, phases=phases, steps=steps, rows=np.arange(130))
    ds = SimpleNamespace(episodes=["ep0"], _episodes={"ep0": ep})

    sched, stats = make_trimmed_schedule(
        ds, 200, seed=11, horizon_slots=8, final_settle_cap=0.04,  # type: ignore[arg-type]
    )
    # Only rows 62..69 (within horizon_slots=8 of pick_lift onset) move >= 0.15 deg; earlier static rows are trimmed.
    assert stats["pick_close_force"][1] == 8
    settle_count = sum(1 for r in sched if r.phase == "final_settle")
    assert settle_count == 8  # 4% of 200

    # Verify place_lower also trims commit-8 static plateaus strictly under horizon_slots=8.
    pl_state = np.zeros((40, 20), dtype=np.float32)
    pl_state[20:, 0] = (np.arange(20, dtype=np.float32) + 1.0) * np.deg2rad(0.2)
    pl_ep = SimpleNamespace(
        state=pl_state, stop=np.full(40, 40, dtype=np.int64),
        phases=np.array(["place_lower"] * 40), steps=np.full(40, 4, dtype=np.int64), rows=np.arange(40),
    )
    _, pl_stats = make_trimmed_schedule(SimpleNamespace(episodes=["ep0"], _episodes={"ep0": pl_ep}), 64, seed=3, horizon_slots=8)  # type: ignore[arg-type]
    assert pl_stats["place_lower"][1] == 27  # rows 12..38 move >= 0.15 deg within 8 slots; static rows 0..11 & last row trimmed


def test_wrist_aug_zero_spatial_shift_and_oversample_cap() -> None:
    """Verify photometric-only wrist aug preserves edge location and pool caps <= 3.0x."""
    from types import SimpleNamespace
    from train_track3_full_fast import _sample_trimmed_pool  # noqa: PLC0415

    # Sharp vertical step edge at x=40: zero spatial warp must keep max gradient exactly at column 40.
    rng = np.random.default_rng(99)
    edge_img = np.full((2, 144, 192, 3), 60, dtype=np.uint8)
    edge_img[:, :, 40:] = 200
    aug = augment_training_rgb(edge_img, rng, spatial_jitter=0.0)
    for b in range(2):
        grad_x = np.abs(np.diff(aug[b].astype(np.float32).mean(axis=(0, 2))))
        assert int(np.argmax(grad_x)) == 39

    # Tiny place_open_clear pool (20 frames) vs transport (200 frames): cap <= 3.0 * 20 = 60, excess goes to transport.
    refs = ([SampleRef("ep0", i, 6, "place_open_clear") for i in range(20)]
            + [SampleRef("ep0", 100 + i, 5, "transport") for i in range(200)])
    weights = {"place_open_clear": 100.0, "transport": 1.0}
    sched = _sample_trimmed_pool(refs, 260, seed=5, weights=weights, max_oversample=3.0)
    assert len(sched) == 260
    poc_cnt = sum(1 for r in sched if r.phase == "place_open_clear")
    tr_cnt = sum(1 for r in sched if r.phase == "transport")
    assert poc_cnt == 60 and tr_cnt == 200

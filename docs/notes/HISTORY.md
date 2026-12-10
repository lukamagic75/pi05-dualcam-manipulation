# Project History Causal Ledger

## 前期关键里程碑摘要 (2026-11-27 ~ 2026-12-07)
- **Phase 0 & Gate 2A (Track 1→2→3)**：定位 25 Hz 绝对动作抄写捷径与单腕窄视野盲区导致 `0/8`；Track 3（`base_0_rgb + left_wrist_0_rgb`）+ `noise_avg=4, commit=8` 实现首次 Tier 1 通过（`9.15mm`, `28.7mm` lift）。
- **Gate 2B & Option A / Stage 1 (`polish400`)**：确认 `--zero-state-velocities`（`state[10:20]=0`）+ `--hand-noise-std` + 裁剪启动静止帧（`object_settle/pick_open_source/pick_preshape=0.0`）治愈 `t=0` 驻留，Stage 1 达 **Pair 1 10/10 Tier 1 + 8/10 物理完成 + 单腕 `0.11mm`**。
- **P1→R2 (`p1-r2/export-final`)**：去时钟 `configs/pair_prompts.json` + 槽位级 `base_cam_dropout` + `lr=8e-6`，达 **Pair 1 `10/10 phys=True` + 单腕 `1.78mm` + Pair 2 `3/3`**（锁定为最佳安全基线）；Pair 3/4 因原示教 `transport` 过慢及 `release` 未全开而卡滞。
- **Option 2B (`final80-v2-fast-p34` → `fast-p34-r2`)**：保留 Pair 1–2 字节一致，重构 Pair 3–4 连续加速及全张开 `release`，消除 Pair 3 `place_approach->place_lower` 停顿并在 `R2` 首通 **`train` 连续 4/4 + `dev` iso P4 `3.18mm`**（`dev` P1 未起抓、`dev` iso P3 跌落）。

## 近期迭代因果账本 (R4 - R7)

### R4 (`stage2-80ep-full8-fast-p34-r4-1500steps`, 2026-12-08)
- **改动**：`train_track3_full_fast.py` 将全非启动相纳入 `HORIZON=50 (0.02°)` 保护，关闭空间仿射增强（`spatial_jitter=0.0`），增 `3.0x` 过采样水满封顶，`1500` 步。
- **实测**：`step=1500 ema` 全 8 阶段 **`0/8` `phys=True`**（P1–P3 广泛合指静止僵死、`dev P2` 撞 `unity_0010`）。
- **证伪假设**：“`h=50` 全相保护可消除跨相断层并提升闭环”被证伪——实测使 `--commit 8` 全静帧 `s0` 从 `0%` 暴涨至 `pick_close_force 51.4% / pick_lift 26.0%`，制造静止不动点。

### R5 (`stage2-80ep-full8-fast-p34-r5-1000steps`, 2026-12-08 ~ 12-09)
- **改动**：回退 `long_horizon_phase` 至仅 `{"transport", "place_approach", "place_lower"}`（其余恢复 `h=8, 0.15°`），`pick_close_force=1.0`，`1000` 步。
- **实测**：`ema` **`3/8`**（首愈 `dev P1` `1.01mm`，`train P1/P2` PASS，`dev P2` 未松指，`train P3` 漏抓）；`raw` **`3/8`**（首次打通 `dev iso P4` `6.74mm` 且 `dev iso P3` 送达 `3.30mm` 后回抓）。
- **证伪假设**：“`place_lower` 需 `h=50` 防断层”被红队排查证伪——`Pair 2 place_lower` 在 `h=50` 下含 `30.9%` 静帧导致 `dev P2` 爬行超时，且 `ema 1000` 欠收敛。

### R6 (`stage2-80ep-full8-fast-p34-r6-1500steps`, 2026-12-09 ~ 12-10)
- **改动**：将 `place_lower` 移入 `h=8, 0.15°` 彻底消零静帧，`final_settle_cap=0.04`，`pair_weights=1.8,1.5,2.6,2.6`，`ema_decay=0.975`，`1500` 步（存 `1000/1250/1500`）。
- **实测**：`1000 ema` **`4/8`**（首通 `ema dev iso P3` `5.48mm`，仅 `P2` 欠收）；`1250 ema` **`5/8`**（P1/P2 全过+P4 过，0 例触底不松指，P3 中央底座碰撞）；`1500 ema` **`4/8`**（`train P2` 退化+P3 碰撞）。
- **证伪假设**：“延长至 1500 步 + 加倍 `final_settle_cap=0.04` 可兼顾 P2/P3”被 Curve B 证伪——`1250/1500` 在 P3 出现 `qh≈0, d8≈0.2°` 无合指静止锁死（`1000 ema` 与 `R5 raw` 均无此病）。

### R7 (`stage2-80ep-full8-fast-p34-r7-1200steps`, 2026-12-10 运行中)
- **改动**：保留 `place_lower h=8`、视觉增广与 `3.0x` 封顶；回调 `pair_weights=1.8,1.9,2.5,2.2`、`final_settle_cap=0.02`、`pick_close=3.5 / pick_close_force=0.8 / place_retreat=2.0 / recenter_pos2=1.5`、`ema_decay=0.985`，`1200` 步（存 `800/1000/1200`）。
- **实测**：预检 `pytest 6/6`、`kept=76.9%`、`final_settle≈2.00%`；运行中无异常，待 `1200` 完训后评测 `1000 -> 1200 -> 800`。
- **证伪/风险边界**：若 R7 `1000/1200` 仍卡 P3 静止锁死，终止超参调优，直接截断 P3 `pick_close_force` 静帧。

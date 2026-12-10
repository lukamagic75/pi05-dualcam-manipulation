# Current Project State (2026-12-10)

## 当前运行态
- **任务**：R7 全量微调 `stage2-80ep-full8-fast-p34-r7-1200steps`（`<REMOTE_HOST>`，`4×RTX 3090`，`2026-12-10 13:09 CST` 启动）
- **路径与日志**：日志 `$PI05_RUNS_ROOT/fast_p34_r7_1200.log`；产物 `$PI05_RUNS_ROOT/stage2-80ep-full8-fast-p34-r7-1200steps`
- **进度快照**：`step=905/1200`（均速 `~22.3s/step`，`loss=0.00207`，`grad_norm=0.0687`，`0` 异常）；`export-000800/{ema,raw,manifest.json}` 已完整落盘，4 卡 `100%` 续训至 `1000 / 1200` 步。
- **最佳安全基线（冻结）**：`$PI05_RUNS_ROOT/stage2-80ep-full8-p1-r2-pair234fix-1000steps/export-final`（`ema`，Pair 1 `10/10` + 单腕 `1.78mm` + Pair 2 `3/3`）

## 代码与数据真值锚点
- **Git 仓库对齐**：`lukamagic75/pi05-dualcam-manipulation`（基线 `8d52c26`）；核心文件同时以 SHA-256 锚定。
- **核心代码（R6 == R7 零代码改动）**：`train_track3_full_fast.py` `0e1fb74b`；`eval_track3_actor_v2.py` `9718396c`；`dataset=$PI05_DATASET_ROOT`（`final80-v2-fast-p34-r2`）
- **R6 vs R7 配置锚点**：
  - R6：`phase_weights_stage2_r6.json` `670ecc8a`；`launch_stage2_r6.sh`
  - R7：`phase_weights_stage2_r7.json` `36bdd9db`；`launch_stage2_r7.sh`
  - R7 仅改 4 处：`pair_weights=1.8,1.9,2.5,2.2`、`final_settle_cap=0.02`、`phase_weights (pick_close=3.5, pick_close_force=0.8, place_retreat=2.0, recenter_pos2=1.5)`、`1200` 步 / `ema_decay=0.985` / `--save-at-steps 800,1000`
- **`stats.json` 锚点**：`stats.json`（SHA-256 `d0d2d0c352c9cd67f2cb2b67f10a64edf4cdbabeda703a924ead28913525f9eb`，与 R6 及 `p1-r2` 完全一致）
- **R7 预检签名**：`pytest` `6 passed (7.61s)`；`--dry-run-cpu` `kept=484544/629920 (76.9%)`，`by_pair={1:8229, 2:8686, 3:11428, 4:10057}`，`final_settle_by_pair=1.99%–2.00%`，`pair3 pick_close=1160 / pick_close_force=266 / pick_lift=1325`

## 完训验收门控与红队止损线
1. **全 8 阶段串行门控**：按 **`export-001000` → `export-final` (`1200`) → `export-000800` (`ema`)** 顺序执行 `eval_stage2_full8_physical.py`（`train_131_000:continuous:1-4`, `dev_131_001:continuous:1-4`, `dev_131_001:isolated:3`, `dev_131_001:isolated:4`），同步核对所有 `keyframes_*.png` 与接触日志。
2. **防遗忘复验门控**：任一 checkpoint 达 **`8/8 phys=True` 且 `robot_env=0.00 mm`**，立即跑 `run_track3_eval_parallel.py --verify-mode full`，验证 **Pair 1 未见 10 摆位（目标 `>=8/10`）+ `dev_131_001 --drop-base-cam`（`phys=True`）**。
3. **红队止损线**：若 `1000 / 1200` 步仍卡 Pair 3 张手静止锁死，**严禁再开 R8 微调超参**，立即切入数据/控制层截断或降采样 Pair 3 `pick_close_force` 静滞段。

## 零 Token 守护脚本
- 脱敏通用脚本：`scripts/watch_and_eval.sh`（支持 `--mode local|remote` 与 `--self-test`）
- 证据输出：`EVAL_DIGEST.md`（完训自动生成 `<=50` 行紧凑摘要并回传远端运行目录）

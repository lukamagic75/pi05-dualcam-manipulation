# Project Knowledge Baseline (Hard Constraints & Verified Specs)

## 1. 环境与冻结红线
- **远端 GPU 训练机 (`<REMOTE_HOST>`)**：4× RTX 3090 (24 GB)，`TMPDIR`、日志、ckpt 一律放在大容量数据盘 `$PI05_WORK_ROOT`（通过环境变量注入）；底模 `$PI05_BASE_CKPT`（SHA256 `0eb11ca9...`）。
- **本地仿真机**：MuJoCo `3.16.0`（`$PI05_LOCAL_PYTHON`），reference workcell 资产包（`mujoco_workcell_131`）。训练机无 MuJoCo；长耗时跨 SSH 评测需加防休眠（如 `caffeinate -dims`）与 `--actor-timeout 1200`。
- **绝对冻结清单**：严禁修改 `eight_step.py`、`evaluate.py`、`final80-v1`、`data_full80`、`final80-v2-fast-p34-r2`、`p1-r2/export-final`。`--init-from-export` 的 `--output` 启动前必须不存在，日志重定向在 `$RUN_DIR` 外部。

## 2. 双相机、状态与动作硬约定
- **双相机输入 (`192×144` RGB)**：`observation.images.base_0_rgb`（slot 0 第三人称固定全景）+ `observation.images.left_wrist_0_rgb`（slot 1 腕部），mask `[True, True, False]`。
- **Dropout 规范**：`PI05Policy._preprocess_images` 按字典顺序编码，**严禁 `del batch["observation.images.base_0_rgb"]`**（会导致腕图错位到 slot 0）；必须使用 `install_base_cam_slot_dropout` 将 slot 0 置 `-1.0` 且掩码 `[False, True, False]`。
- **状态与动作 (`25 Hz`, `COMMIT=8`)**：`state` 20D（前 10D 为 6 臂角+4 手指，后 10D 为速度）；**`--zero-state-velocities` 强制置零 `state[10:20]=0`**，打破历史速度抄写不动点。动作 10D 为绝对目标（`6` 臂角 + `4` 手部通道）。
- **视觉增广红线**：`spatial_jitter=0.0`（关闭空间仿射，防止破坏无外参补偿的手眼标定），仅保留光度与高斯噪声；`hand_noise_std=0.008`、`state_noise_std=0.002`。

## 3. `stats.json`、采样裁剪与示教约束
- **`stats.json` 复用**：所有基于 `p1-r2` 的热启必须沿用冻结 `stats.json`（SHA-256 `d0d2d0c352c9cd67f2cb2b67f10a64edf4cdbabeda703a924ead28913525f9eb`）。加速数据集带来的 `q01/q99` 越界率升高系静帧分母缩小，物理极值仍在 Pair 1/2 范围内，严禁重算。
- **`HORIZON=50` 与 `h=8` 裁剪边界**：仅 `{"transport", "place_approach"}` 纳入 `h=50 (0.02°)` 保护；**其余含 `place_lower` 的阶段必须使用 `h=8, 0.15°`**，否则 `--commit 8` 会吸入大量 `s0` 静帧制造死锁（R4/R5 已实证）。
- **零权重排除与采样封顶**：`object_settle=pick_open_source=pick_preshape=0.0` 从采样池剔除，治 `t=0` 静止驻留；单 phase 过采样上限 `3.0x` 水满重分配；`final_settle_cap` 硬封顶切片（R7=0.02），不受 `phase_weights["final_settle"]` 压制。
- **`retarget.py` `6.60s` 红线**：Pair 3/4 `pick_lift` 不可短于 `168` 帧（`6.72s`），确保对齐平滑退出。

## 4. 推理、训练与物理验收口径
- **推理标准配置**：`--weights ema --noise-avg 4 --commit 8`（`2^20` 独立查询种子步长，`commit=4` 反而放大抢跑与碰撞）。短周期若 `ema` 滞后需对照 `raw`；`train_track3_full_fast.py` 中 `effective_decay = decay ** ema_every`（`0.985^4 = 0.9413`）。
- **物理过关判定 (`phys=True`)**：需同时满足 `true_max_lift_mm >= minimum_lift_mm`（非 `eight_step.py` 固定 `t=24.92s` 钟差）、`target_xy`、`target_z_and_orientation`、`supported_release`、`stable`、`contact_limits`、`no_solver_warning`，且 **`robot_environment = 0.00 mm`**。
- **人工审核硬规则**：每次闭环评测结束必须同时检查 `FULL8_SUMMARY.json` / `RESULT.json` 与 `keyframes_*.png`（由只读 subagent 目检），明确区分「未合指静止锁死」「未松指」「运行中断」三类故障。

## 5. 测试与运维规范
- **FSDP2 拓扑**：`train_track3_full_fast.py` 仅分片 `_joint_pairs` + root `reshard_after_forward=False`，冻结无用 `gemma_expert.lm_head.weight`（263.3M）；**禁止单独分片 `vision_tower.encoder.layers`**。
- **测试边界**：CPU `pytest` 仅在 GPU 训练环境带 `CUDA_VISIBLE_DEVICES=""` 执行；无 PyTorch/GPU 机器仅运行 `py_compile` 与模拟仿真。长时间跨 SSH 闭环评测必须开启防休眠与 `--actor-timeout 1200`。

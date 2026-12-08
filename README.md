# π0.5 Dual-Camera 8-Stage Manipulation Pipeline

面向 **6-DOF 机械臂 + 三指灵巧手** 的双视角（第三人称全景 `base_0_rgb` + 腕部相机 `left_wrist_0_rgb`）π0.5 全量微调、断点续仿与 MuJoCo 物理闭环评测框架。涵盖工业物流场景下连续 **4 对抓放（8 阶段）** 搬运任务：

1. **Pair 1 (Step 1–2)**：从 AGV 抓取无人机（UAV），放置到雕刻工位并复位回中；
2. **Pair 2 (Step 3–4)**：从 AGV 抓取托盘（Tray），放置到黑色传送带；
3. **Pair 3 (Step 5–6)**：从雕刻工位抓起无人机，放置到装配工位；
4. **Pair 4 (Step 7–8)**：从装配工位抓起无人机，精准放入第 4 步放置在同一传送带上的托盘。

---

## 核心技术特性

- **双视角互补 + 单腕容错训练**：`Track3Adapter` 对齐全景相机与腕部相机输入，支持逐样本独立 `base_0_rgb` slot-preserving dropout（`0.25–0.30`），在无第三视角相机的真机现场可直接切为 `--drop-base-cam` 单腕模式。
- **破除静态吸引子与速度捷径**：使用相对动作编码、去速度状态输入（`state[10:20] = 0`）、腕图纯光度增强（零空间仿射扰动以保护手眼标定）、以及面向 `HORIZON=50` 的阶段衔接保护与 `3.0x` 单阶段过采样水满配额控制（`make_trimmed_schedule`）。
- **无时钟 4-Pair 语义指令**：用 4 条完整的搬运指令（[configs/pair_prompts.json](configs/pair_prompts.json)）替代依赖示教时间戳切换的子阶段词表，实现单趟无时钟闭环部署。
- **4 卡 FSDP2 全参数高效微调**：FP32 主权重 + SigLIP/Gemma BF16 混合精度 + CPU AdamW 优化器卸载 + 分片 EMA 追踪，可在 4× RTX 3090（24 GB）上以 ~`22.5 s/step` 完成 `1.3B` 级 π0.5 全参微调。

---

## 快速开始（5 步跑通）

```bash
# 1. 安装依赖（需已配置 PyTorch + LeRobot π0.5 环境）
pip install -r requirements.txt

# 2. 下载并解压 GitHub Release 中的 MuJoCo 独立相对路径工作单元场景包（约 29 MB）
mkdir -p assets && tar -xzf mujoco_workcell_131.tar.gz -C assets/

# 3. 验证环境与 CPU 单元测试（6 项核心训练修复单测）
PYTHONPATH=src/track3:src/plan_b pytest -v tests/test_p1_training_fixes_cpu.py

# 4. 配置环境变量并执行训练前 80 集 CPU Dry-Run 自检
export PI05_BASE_CKPT=./checkpoints/pi05_base
export PI05_DATASET_ROOT=./data/final80-v2-fast-p34-r2
export PI05_SIDECAR_DIR=./data/data_fast_p34_r2_sidecar
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src/track3:src/plan_b python3 src/track3/train_track3_full_fast.py \
  --dry-run-cpu --dataset "$PI05_DATASET_ROOT" --sidecar-dir "$PI05_SIDECAR_DIR" \
  --episodes train_131_000 --stages 1 2 3 4 5 6 7 8 \
  --prompts configs/pair_prompts.json --phase-weights configs/phase_weights_stage2_r4.json \
  --pair-weights 2.0,1.5,2.5,2.0 --zero-state-velocities --trim-static-frames --trim-horizon-slots 8

# 5. 启动 4 卡 FSDP2 全量微调
bash scripts/launch_stage2_r4.sh 1500
```

---

## 详细用法

### 1. 断点续仿重录加速轨迹（Pair 3–4）
`src/track3/build_fast_p34_dataset.py` 从第 2 对完成断点（`row 3985, t=159.40 s`）继续 MuJoCo 仿真，加速 Pair 3/4 超慢搬运段、提前至 `release` 阶段彻底松爪，并渲染双相机同步图像流式拼接输出：
```bash
PYTHONPATH=src/track3:src/plan_b python3 -Bu src/track3/build_fast_p34_dataset.py \
  --smoke-only --episodes train_131_000
```

### 2. 非阻塞全 8 阶段物理闭环评测
`src/track3/eval_stage2_full8_physical.py` 支持连续 Pair 1–4 物理推进及单 Pair 隔离验证（同时记录真实物理抬升 `true_max_lift_mm`、终点 XY/Z 误差与 3 类穿透深度）：
```bash
PYTHONPATH=src/track3:src/plan_b python3 -Bu src/track3/eval_stage2_full8_physical.py \
  --export ./runs/stage2-80ep-full8-fast-p34-r2-1000steps/export-final \
  --weights ema --output-root ./eval_out/full8_ema \
  --jobs train_131_000:continuous:1-4 dev_131_001:continuous:1-4 dev_131_001:isolated:3 dev_131_001:isolated:4
```

### 3. Pair 1 未见 10 摆位 4 卡并行交付评测（含单腕兜底）
```bash
PYTHONPATH=src/track3:src/plan_b python3 -Bu src/track3/run_track3_eval_parallel.py \
  --export ./runs/stage2-80ep-full8-p1-r2-pair234fix-1000steps/export-final \
  --output-root ./eval_out/unseen10 \
  --registration configs/unseen_10_poses.json \
  --cases dev_131_001 dev_131_002 dev_131_003 dev_131_004 dev_131_005 \
          dev_131_006 dev_131_007 dev_131_008 dev_131_009 dev_131_010 \
  --weights ema --spec dev_131_001:ema:drop:dev_131_001_ema_wristonly \
  --gpus 0,1,2,3 --noise-avg 4 --commit 8 --verify-mode full
```

---

## 实验结果与关键帧展示

### 已验证里程碑表现（MuJoCo 闭环实测）

| 模型里程碑 | 评测范围 | 物理完成结果 | 关键误差与碰撞 |
| :--- | :--- | :--- | :--- |
| **`p1-r2 (ema)`** | Pair 1 未见 10 摆位 + 单腕兜底 (`--verify-mode full`) | **`10 / 10` 通过 + 单腕通过**（`11/11` `t1=True`, `12.60–14.40 s`） | 未见 10 摆位 `0.09–3.70 mm`；单腕 `1.78 mm`；全集 `robot_env = 0.00 mm` |
| **`p1-r2 (ema)`** | Pair 2 连续/孤立闭环 | **`3 / 3` 通过** | 终点 XY 误差 `2.44–5.40 mm`，`robot_env = 0.00 mm` |
| **`fast-p34-r2 (ema)`** | `train_131_000` 连续 Pair 1–4 全 8 阶段 | **连续 `4 / 4` 全通过** | P1 `0.77 mm`、P2 `2.61 mm`、P3 `3.87 mm`、P4 `2.67 mm`，全程 `robot_env = 0.00 mm` |

> 注：针对 `fast-p34-r2` 在未见扰动 `dev_131_001` 上的泛化退化（已定位为 `h=8` 衔接断层、腕图仿射扰动与采样失衡），R4 修复训练（`launch_stage2_r4.sh`）已落地对应修复并正在迭代验证中。

### 关键帧可视化（上方：全景 `base_0_rgb`，下方：腕部 `left_wrist_0_rgb`）

| 连续 8 阶段全通 (`train_131_000`) | Pair 1 未见摆位双视角 (`1.50 mm`) |
| :---: | :---: |
| ![Full 8-stage continuous pass](docs/assets/full8_continuous_pass.png) | ![Pair 1 unseen dualcam](docs/assets/pair1_unseen_dualcam.png) |

| Pair 1 单腕兜底 (`--drop-base-cam`, `1.78 mm`) | 断点续仿加速 Pair 3–4 示教验证 |
| :---: | :---: |
| ![Pair 1 unseen wrist-only](docs/assets/pair1_unseen_wristonly.png) | ![Fast Pair 3-4 teacher demo](docs/assets/fast_p34_teacher_demo.png) |

---

## 仓库目录结构

```text
.
├── configs/        # 任务指令、阶段采样权重、未见 10 摆位配置、训练集列表
├── docs/           # 真机 Pair 1 上车方案与关键帧展示图
├── scripts/        # 4 卡 FSDP2 启动脚本与 MuJoCo 相对路径打包器
├── src/
│   ├── plan_b/     # 动作窗口构建、Adapter、基础 FSDP2 训练与评估组件
│   └── track3/     # 双相机数据加载、加速训练、并行/全 8 阶段物理闭环评估与断点续仿工具
└── tests/          # CPU 单元测试（Prompt 路由、独立 Dropout、光度增强、采样上限）
```

---

## 常见问题

1. **为什么 Git 仓库里不包含数据集与大模型权重？**
   80 集双相机数据集（`>50 GB`）及官方 π0.5 基础权重（`~13.5 GB`）体积较大。请分别从官方渠道准备 π0.5 checkpoint（`PI05_BASE_CKPT`），并从本项目 GitHub Release `v0.1.0` 下载 `mujoco_workcell_131.tar.gz`（约 `29.05 MB`）以启用仿真与评测环境。
2. **如何在无第三视角相机的真机上先跑通单臂测试？**
   参考 [真机 Pair 1 最小上车与 Sim+Real 混训方案](docs/REAL_ROBOT_PAIR1_PLAN.md)，开启 `--drop-base-cam` 与 `state[10:20]=0.0`，配合异步双线程 + chunk blending 调度满足 `25 Hz` 控制节拍。

## License

本项目代码与文档基于 [MIT License](LICENSE) 开源。

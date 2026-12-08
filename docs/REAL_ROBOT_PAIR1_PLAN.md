# P2 真机 Pair 1 (`collect_01`) 最小上车与 Sim+Real 混训方案

- **基线模型**：`stage1-80ep-step12-blueprint-polish400/export-final`（`raw` 权重；10 个扰动摆位 `8/10` 物理完成；`dev_131_001 --drop-base-cam` 单腕兜底 `0.11 mm` 零碰撞）。
- **对应真机入口**：`<Windows-RealSense-Capture-Toolkit-v5>` 中的 `field_capture/collect_01_agv_drone_to_engraver.py`（`route_id="01"`，`source_steps=(1, 2)`，动作 `("HMIRobotCatchAUVFromAGV", "HMIRobotPutDownAUVIntoCurving")`，终点 `"ChildCMDRobotRecenterTray.pos2"`）。
- **当前工具链边界**：`field_capture/capture/safety.py` 的 `refuse_live()` 明确声明该交付件**仅包含离线 mock 与被动接收现场数据，尚未交付现场运动适配器**；上真机闭环前必须另行完成经签核的控制写入桥接与硬件急停联锁验证。

---

## 1. RTX 3090 单腕推理延迟实测与 25 Hz 闭环架构

实测脚本 [bench_wristonly_latency.py](../src/track3/bench_wristonly_latency.py) 在单卡 RTX 3090 (`cuda:0`)（`NVIDIA GeForce RTX 3090`，`num_inference_steps=10`，`warmup=5`，`iters=30`）实测结果已保存至 [p2_polish400_wristonly_latency.json](`p2_polish400_wristonly_latency.json`)：

| 模式 | `--drop-base-cam` | `noise_avg` | Mean (ms) | P50 (ms) | P95 (ms) | Max (ms) | 吞吐 (chunk/s) | 满足 `commit=8` (<320 ms) | 满足单步 40 ms |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 单腕兜底 | `True` | `1` | 400.11 | 399.48 | 404.82 | 406.11 | 2.50 | 否 | 否 |
| 单腕兜底 | `True` | `2` | 412.40 | 412.27 | 417.77 | 420.06 | 2.42 | 否 | 否 |
| 单腕兜底 | `True` | `4` | 413.57 | 413.31 | 416.41 | 420.33 | 2.42 | 否 | 否 |
| 双视角对照 | `False` | `4` | 415.09 | 414.92 | 419.93 | 420.46 | 2.41 | 否 | 否 |

### 关键结论与 25 Hz 调度设计
1. **减 `noise_avg` 收益极小**：`noise_avg` 从 `4` 降到 `1` 仅省约 `13.5 ms`（`3.3%`）；`drop_base_cam` 仅省 `1.5 ms`（因 `base_0_rgb` 走零掩码而非裁图输入）。耗时主要来自 `PI05` 视觉语言主干前向与 `10` 步 flow denoising。
2. **禁止同步阻塞推理**：所有配置单次推理均约 `400–420 ms`，超过 `commit=8` 周期（`8 × 40 ms = 320 ms`）。若同步阻塞推理，机械臂每 8 步会停顿约 `414 ms`（丢 `10` 拍控制节拍），造成急停或抖动。
3. **采用“异步双线程 + 延迟补偿 Chunk Blending”**：
   - **推理参数**：保留 `noise_avg=4`（仅比 `1` 慢 `13.5 ms`，可维持方差抑制；或视显存压力退到 `noise_avg=2`）。
   - **25 Hz 控制线程**：严格每 `40 ms` 从当前生效的 `50` 步（`2.0 s`）chunk 队列弹出 1 帧下发，绝不等待推理线程。
   - **异步推理线程**：每 `12–16` 拍（`480–640 ms > p95 418 ms`）以 `t_obs` 快照触发一次推理；收到结果（`t_done`）后，按实测耗时计算对齐偏移 `d = round((t_done - t_obs) / 0.04)`（典型 `10–11` 步），跳过前 `d` 步，用线性或余弦权重将新 chunk 的 `[d : d + B]`（`B = 4..8` 步）与旧 chunk 剩余轨迹平滑混合。
   - **后续可选加速（未验证，必须重测闭环精度后才可启用）**：在已通过真机安全测试的权重上评估 `num_inference_steps=5` 或 TensorRT / `torch.compile`。

---

## 2. Sim-to-Real 接口核对清单（`collect_01` vs `polish400`）

核对来源：`polish400/train_config.json`、`polish400/stats.json`、[track3_adapter.py](../src/track3/track3_adapter.py)、`windows_color.py` 与 `source_hooks.py`。

| 接口项 | 仿真/训练约定 (`polish400`) | 真机来源 (`Windows v5 工具包`) | 上车前必做核对/转换 |
| :--- | :--- | :--- | :--- |
| **任务 Prompt** | `'pick uav from agv and place onto curving station'`（`train_config.json` 已直接用 `pair_1` 语句） | `collect_01_agv_drone_to_engraver.py` (`route_id="01"`, `source_steps=(1, 2)`) | 固定传该英文字符串；注意工具包后续映射 `collect_02 -> "04"`、`collect_03 -> "02"`、`collect_04 -> "03"` |
| **腕部图像格式** | RGB8 `(144, 192, 3)` `uint8` -> `Track3Adapter` 内转 float `/255` 并 `resize_with_pad_torch(..., 224, 224)` | RealSense 原生 `BGR8`（`windows_color.py` 按行 `stride >= width * 3`） | 必须先剥离每行 stride padding，再做 **`BGR -> RGB` 通道翻转**，再 resize 到 `(144, 192, 3)` `uint8` |
| **第三视角掩码** | `observation.images.base_0_rgb` + mask `False` (`--drop-base-cam`) | 无第三视角相机，仅单腕 | `base` 传入零张量且 `image_masks["base_0_rgb"] = False` |
| **6 轴臂位置 `state[0:6]`** | 弧度 `rad`；`polish400 q01..q99`: `J1[-1.25,-0.04], J2[-1.98,-1.27], J3[-1.49,-0.09], J4[-2.87,-1.52], J5[1.52,1.64], J6[-2.23,-1.07]` | `arm_feedback.arm_pos_deg` (`p.jt_cur_pos`，单位 °) | 执行 **`np.deg2rad`**；上电静止态与 2 个标定位逐轴比对零点偏置和正负号，确认与 MuJoCo `qpos[0:6]` 一致 |
| **3 指位置 `state[6:9]` 与 `state[9]`** | `state[6:9]` 为 `[0, 1]` 逻辑归一化弯曲度（`q99`: `0.128, 0.283, 0.283`）；`state[9] = 0.0` (`spread`) | `hand_rx` CAN 原始帧 (`can_id`, `data_hex`) | 严禁直接喂原始 CAN 编码/tick，必须严格对齐 `lingbot_export` / MuJoCo 逻辑 `[0, 1]` 映射；`state[9]` 固定写 `0.0` |
| **速度槽位 `state[10:20]`** | 训练时开启 `--zero-state-velocities` | `arm_vel_deg_s`（实际不注入） | 推理输入必须全部置零 **`state[10:20] = 0.0`**，杜绝速度自复制 |
| **模型输出 `action[0:10]`** | `action[0:6]` 为相对当前 `state[0:6]` 的弧度增量 `delta_rad`（`q01/q99` 最大单步增量约 `[-0.46, +0.37] rad`）；`action[6:9]` 为指弯目标；`action[9]` 为 spread | 机械臂关节目标与手爪 CAN 下发 | 逐拍解码 **`q_target = q_cur_rad + delta_rad`** 再转度；手爪目标 clip 到 `[0.0, 1.0]` 后按标定表转 CAN 指令；`action[9]` 固定 `0.0` |

---

## 3. 真机控制外层三道硬护栏（Controller Safety Wrapper）

在推理节点与底层机械臂/灵巧手写接口之间，强制包裹独立安全过滤层（所有阈值在上真机前由现场工程师签核）：

1. **单步关节增量与手爪速率硬限幅**：
   - 机械臂：逐轴限制每 `40 ms` tick 的关节跳变 `|q_cmd - q_cur| <= delta_max_rad`（首轮联调建议从 `0.025–0.040 rad/tick`，即约 `36–57 °/s` 起步，严防未收敛跳变抽打）；
   - 手爪：限制 `|h_cmd - h_prev| <= 0.05 / tick`，并对连续开合抖动做滞回滤波。
2. **关节软限位、工作空间电子围栏与控制器故障联锁**：
   - 关节空间：裁剪在各轴安全区间 `[q_min_safe, q_max_safe]` 内（初期可略宽于 `polish400` 数据分布并留撞机裕量）；
   - 笛卡尔围栏（FK 实时校验）：设定最小安全 Z 高度（桌面/AGV 高度地板）及 AGV/雕刻机周边禁入包络，超界立即拦截并降级为 Hold；
   - 硬件状态联锁：每帧检查 `arm_feedback` 中的 `EmergencyStop`、`collisionState`、`safety_stop0_state`、`safety_stop1_state`，任意非零立即停机退出，**严禁自动回退或重试**（延续 `safety.py` 原则）。
3. **推理超时看门狗与丢帧自动 Hold**：
   - 若后台推理线程超过 `600 ms` 未更新可用 chunk、剩余队列少于 `8` 拍、或 `wrist_rgb` 帧时间戳停滞/断流超过 `120 ms`，控制器立即切入 **`HOLD` 状态**：锁存当前实测 `q_cur` 下发（零速度保持），**保持当前夹爪力度**（抓持中绝不自动张开以防摔落无人机）。

---

## 4. 拿到 30–50 条真机 Pair 1 轨迹后的 Sim + Real 混训接入步骤

1. **连续 25 Hz 对齐导出（严禁混用稀疏控制点）**：
   - 从 `arm_feedback`（40 ms 周期）与 `wrist_rgb`（按接收单调时钟对齐）、`hand_rx`/`hand_tx` 重采样为严格 `25 Hz` 连续轨迹 `episode_real_*.npz`；
   - 未来 `50` 步动作标签 `action[t, k]`（`k=0..49`）必须由**连续 25 Hz 真实关节反馈状态 `q(t+k+1) - q(t)` 与连续手爪反馈/高频跟踪量**构建，**绝对不能把稀疏下发点 `arm_rpc_tx` 拼成训练动作**。
2. **`stats.json` 分位数覆盖审计**：
   - 先用真机 `30–50` 条轨迹单独统计 `observation.state[0:9]` 与 `action[0:9]` 的 `q01/q99`，与 [stats.json](`stats.json`) / `polish400/stats.json` 逐维对比；
   - 若真机某轴关节角度或手爪工作区超出仿真 `[q01, q99]` 范围超过 `10%`，必须基于 **Sim + Real 混合池重新计算 `stats.json`**（`Track3Adapter` 分位数归一化依赖该文件），再做短程热启，不能硬截断或沿用旧统计量直接强训。
3. **单腕与双视角统一混训配置**：
   - 为真实样本打标记 `_drop_base_cam = True`（因真机无第三视角），仿真样本继续保留双视角并启用 `--base-cam-dropout 0.30` 与 `--image-aug`；
   - 以已验证的 `polish400` 或后续 P1 模型为 `--init-from-export`，初期按 **Sim 50% : Real 50%**（或 `30% : 70%`）混合采样热启 `500–1,000` 步，分别在仿真 10 摆位（`--drop-base-cam`）与真机留出摆位上验收。

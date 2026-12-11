# 人形机器人全身搬箱操作（CarryBox）项目进展汇报
## —— 基于 SuperMimic 可微世界模型（WM-BPTT）替换原版 SUGAR PPO 的架构升级与 Sim2Sim 验证

> **汇报日期**：2026-12-11  
> **实验平台**：Unitree G1 29-DoF（橡胶手） | IsaacLab 物理训练（2×RTX 4090） → 本地 500Hz MuJoCo Sim2Sim 验证  
> **代码分支**：`v3-carrybox-unified`（实验批次 `CarryBox_sm_v6_sim2real_onboard`）

---

## 一、 核心研究动机：为什么用 SuperMimic 替换原版 SUGAR 的 PPO？

原版 SUGAR 框架采用三阶段流水线（`Stage 1 Refiner → Stage 3 Tracker → Stage 5 Diffusion Generator`），其中底层运动控制（Stage 1 Refiner 与 Stage 3 Tracker）均采用 **Model-Free PPO（RSL-RL / BCPPO）**。在全身双臂接触密集的搬箱任务（`CarryBox`）中，原版 PPO 暴露出三个本质瓶颈：

| 对比维度 | 原版 SUGAR（Model-Free PPO） | 本项目改造（SuperMimic WM-BPTT + EncDec） |
| :--- | :--- | :--- |
| **梯度来源** | 零阶黑盒策略梯度（依赖海量随机探索估计优势函数，接触瞬间方差极大） | **一阶解析反向传播梯度（BPTT）**：通过可微物理世界模型与解析 FK 树，直接沿 32 步接触动力学轨迹反传精确梯度 |
| **收敛速度与采样效率** | Refiner / Tracker 通常需 `3000 ~ 5000+` 轮以上，训练周期长达数十小时 | Refiner **800 轮**收敛（`t0_succ = 0.97~1.00`）；Tracker **1200~1500 轮**在满强度真机延迟/相机遮挡下收敛（`t0_succ = 0.96~1.00`） |
| **接触与动作平滑性** | 依赖探索噪声试错，夹紧箱体与放箱起身阶段易出现高频关节抖动 | 解析奖励直接对 `palm_slip`、手腕/脚踝力矩、动作二阶加速度求导，末端静站速度低至 **`0.011 rad/s`**、落点精度达 **`7.3 mm`** |
| **硬件吞吐架构** | 单卡串行采集与更新，物理仿真与网络反传互相等待 | **双卡异步 Actor-Learner 流水线**（`GPU 0` 负责 IsaacLab 4096 环境仿真 + WM 更新，`GPU 1` 并行执行 32 步 BPTT 策略与 Critic 更新） |
| **Sim2Real 鲁棒性扩展** | 仅在理想无延迟仿真中做常规 DR，难以针对性训练相位超前补偿 | 在 32 步可微想象回路中直接注入 **0/20/40ms 因果动作延迟**、**40~60ms/25Hz 机载相机 ZOH 与近胸盲区掌心 FK 补偿**，让 BPTT 自动学会超前相位控制 |

---

## 二、 系统架构与核心技术改造

### 2.1 用 SuperMimic 替换 PPO 的端到端五阶段流水线

本改造对 SUGAR 原生环境零侵入：完整保留了 SUGAR 的 890-D 特权观测（Refiner）、510-D 机载观测（Tracker）与 Stage 5 Diffusion Generator 接口，仅将最耗时的两阶段底层强化学习训练器（Stage 1 & Stage 3）替换为 SuperMimic 引擎：

```mermaid
flowchart LR
    D0["CarryBoxUnified_Steered<br/>(256条运动学轨迹: 直行/侧移/大角度双转身)"] --> S1
    S1["Stage 1: SuperMimic Refiner<br/>(890-D 特权观测, 800轮收敛)"] --> S2
    S2["Stage 2: Refiner Rollout + 清洗<br/>(2033/2033 通过直立门控, 落点中位7.3mm)"] --> S3
    S3["Stage 3: SuperMimic Tracker<br/>(510-D 机载观测 + BC退火 + 真机延迟/相机ZOH, 1500轮)"] --> S4
    S4["Stage 4: Tracker Rollout + HER<br/>(2048环境带20~40ms延迟采样, 进行中)"] --> S5
    S5["Stage 5: Diffusion Generator<br/>(双卡 DDP 81轮热启动, 10Hz闭环规划)"]
```

### 2.2 本项目针对搬箱任务落地的关键工程创新

1. **轻量高效的世界模型与策略架构（借鉴 PartyMimic 融合优化）**
   - 世界模型采用 `4 子步梯形积分` 预测 84-D 机器人-物体联合动力学（`wm_pos = 1.1~1.3 mm`，`wm_obj = 1.2~1.8 mm`）；
   - 策略采用 `EncDec` 编码器-解码器残差结构 + `Muon`（Newton-Schulz 正交化）优化器 + `Polyak EMA` 权重平滑，兼顾高跟踪精度与抗抖动能力。
2. **彻底根治长训 500 轮后的训练崩溃（3 项源码级修复）**
   - 在 [trainer.py](file:///d:/robot/rework/fusion/source/sugar_rl/sugar_rl/supermimic/trainer.py) 中为 Critic/WM 异常值跳过机制增加 EMA 下限与连续跳过上限逃逸，并在跳过期间锁死 `obs_rms` 统计；
   - 修正 `traj_done` 终止分支的 Critic 回归目标为双头无偏均值，并在 [replay.py](file:///d:/robot/rework/fusion/source/sugar_rl/sugar_rl/supermimic/replay.py) 将 frontier 采样截断在 `L - H` 内，杜绝后期价值发散。
3. **“放箱后直立起身不摔倒”全链路硬门控**
   - 解决了早期“机器人放下箱子后起身摔倒却仍被计为成功”的隐患：在训练代理指标、Stage 2/4 轨迹清洗、闭环 `is_latched` 锁存以及 MuJoCo 评测中全部绑定末端直立门槛（`pelvis_z >= 0.58 m` 且 `proj_grav_z <= -0.90`）。
4. **面向 Unitree G1 实机的 Sim2Real 强化设计**
   - **V-cradle 托举抓握 + 零滑移惩罚**（`palm_slip_weight=0.35`）与 `3×` 脚踝/5 N·m 小手腕力矩保护；
   - **机载感知退化建模**：20/40ms 因果动作延迟、40/60ms 相机延迟 + 25Hz ZOH + 外参偏置 + 近胸盲区双掌 FK 姿态估计；
   - **关节减速器摩擦随机化 DR**（腿部 `0.15~0.65`，手臂 `0.04~0.20`）。
5. **本地 500Hz MuJoCo Sim2Sim 物理同构对齐**
   - 修复了 MuJoCo 中三个隐藏物理失配点：① 为橡胶手与箱体开启 `condim="4"` 及真实 `4.5 cm` 手掌接触斑抗扭摩擦（解决弯腰放箱时箱体无抗扭阻尼翻滚）；② 对轴对齐正交长方体启用解析 `<geom type="box">` 多点接触流形并同步 `box_spec.json` 的线/角阻尼；③ 移除肩肘关节未建模的额外 `0.35` 粘滞阻尼。修复后本地 MuJoCo 与服务器 IsaacLab 达到**亚毫米级对齐**（Refiner 落点中位误差 `7.8 mm` vs `7.3 mm`）。

---

## 三、 最新实验结果与项目当前进度

### 3.1 各阶段核心定量指标汇总

| 阶段 / 模型 | 训练配置 | 服务器 IsaacLab 指标 | 本地 500Hz MuJoCo Sim2Sim 实测 | 当前状态 |
| :--- | :--- | :--- | :--- | :---: |
| **数据底座** `CarryBoxUnified_Steered` | 256 条（3:1 训练/验证） | 覆盖直行、侧移微调、大角度空手+抱箱双转身 | `0.34×0.30×0.28 m` / `0.75 kg` 标定箱体 | 已完成 |
| **Stage 1 Refiner** (`refiner.pt`) | 4096 环境，2×4090，**800 轮** | `t0_succ = 0.97~1.00`<br/>`wm_pos = 1.1 mm`, `wm_obj = 1.8 mm` | 原始轨迹 **`3/3 (100%)` 通关**<br/>落点中位误差 **`7.8 mm`**，末端直立率 `100%` | 已完成 |
| **Stage 2 Rollout + 清洗** | 2048 环境采样 | **2033 / 2033 (100%)** 通过直立门控<br/>落点中位误差 **`7.3 mm`**（最大 `2.36 cm`） | 作为 Stage 3 物理命令域训练集 | 已完成 |
| **Stage 3 Tracker** (`tracker.pt`) | 4096 环境，2×4090，**1500 轮**<br/>（BC 退火至 `0.00` + 满强度延迟/遮挡） | `t0_succ = 0.96~1.00`<br/>`wm_pos = 1.3 mm`, `wm_obj = 1.2 mm` | 7 类代表样本 **`7/7 (100%)` 通关**<br/>平均落点误差 **`3.57 cm`**（最大 `4.71 cm`）<br/>箱体落地倾角 **`0.0°`**，末端直立率 `100%` | 已完成 |
| **Stage 4 Tracker Rollout + HER** | 2048 环境（带 20~40ms 动作延迟） | **18,170 条**有效轨迹（732,796 帧）<br/>末端硬门控通过率 **`99.995%`**（仅拒收 1 条） | 作为 Stage 5 物理命令域训练集 | **已完成** |
| **Stage 5 Diffusion Generator** (`generator_54d_v4.ckpt`) | 双卡 DDP 热启动 **81 轮** | 验证集 `val_loss`: `0.0107 → 0.0021` | 零参考轨迹闭环 **`--mode autonomous`**<br/>直行 `5.0 cm` / 左右斜向 `8.7~14.8 cm` / **真机 20ms+40ms 延迟压测 `6.2 cm` 完美通关** | **已完成** |

### 3.2 Stage 3 终版 `tracker.pt`（1500 轮）本地 500Hz MuJoCo 逐条实测明细

在覆盖全部动作类型（直行搬箱、侧向步态修正、大角度原地双转身）的 7 条 `rl_sample` 测试集上，1500 轮终版 `tracker.pt` 全员一次通过，无一掉落、无一翻箱、无一摔倒：

| 测试样本 | 动作类型 | 失败阶段 | 最高抬箱高度 | 最终落点 XY 误差 | 箱体落地倾角 | 末端骨盆高度（直立门控） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `data_000_000_t0` | 经典直行搬箱 | `none`（通过） | `0.683 m` | **`4.7 cm`** | `0.0°` | `0.732 m` (`True`) |
| `data_005_005_t0` | 远距搬箱（~1.93 m） | `none`（通过） | `0.648 m` | **`2.8 cm`** | `0.0°` | `0.736 m` (`True`) |
| `data_020_020_t0` | 中距搬箱 | `none`（通过） | `0.650 m` | **`4.1 cm`** | `0.0°` | `0.732 m` (`True`) |
| `data_060_060_t0` | 常规搬箱 | `none`（通过） | `0.650 m` | **`3.8 cm`** | `0.0°` | `0.736 m` (`True`) |
| `data_120_1144_t0` | 侧向位移微调搬箱 | `none`（通过） | `0.651 m` | **`3.1 cm`** | `0.0°` | `0.733 m` (`True`) |
| `data_180_1204_t0` | 偏角对准搬箱 | `none`（通过） | `0.649 m` | **`3.7 cm`** | `0.0°` | `0.733 m` (`True`) |
| `data_240_1008_t0` | **大角度空手+抱箱双转身（1129 步）** | `none`（通过） | `0.668 m` | **`2.9 cm`** | `0.0°` | `0.729 m` (`True`) |

---

## 四、 最新 Refiner 与 Tracker 实测效果视频（500Hz MuJoCo 50fps 高清录制）

> 所有视频均由本地 500Hz MuJoCo 物理引擎实时仿真渲染（1280×720 @ 50fps），无任何运动学插值或后处理，直接拖入 PPT 即可播放。

### 4.1 Stage 1 最新 Refiner（890-D 特权策略，800 轮，原始未修正轨迹）
- **视频文件**：[refiner_v6_mujoco.mp4](file:///d:/robot/rework/fusion/outputs/CarryBox_sm_v6_sim2real_onboard/report_videos/refiner_v6_mujoco.mp4)
- **汇报看点**：全长 15.1 秒（757 步），直接输入未经物理修正的纯运动学轨迹 `CarryBoxUnified_Steered/data_000`，Refiner 自主产生 V-cradle 双手内收夹紧预压，平稳搬运并精准落入绿色目标框（实测落点误差仅 **`0.77 cm`**），随后松手直立起身（末端骨盆高度 `0.739 m`、躯干倾角仅 `1.91°`）。

<video src="../outputs/CarryBox_sm_v6_sim2real_onboard/report_videos/refiner_v6_mujoco.mp4" controls width="720"></video>

---

### 4.2 Stage 3 最新 Tracker 终版（510-D 机载观测，1500 轮）—— 经典远距搬箱
- **视频文件**：[tracker_v6_1500_carry.mp4](file:///d:/robot/rework/fusion/outputs/CarryBox_sm_v6_sim2real_onboard/report_videos/tracker_v6_1500_carry.mp4)
- **汇报看点**：仅使用 510-D 本体感知历史 + 机载箱体位姿（无特权未来帧、无接触力传感器），完成近 2 米全流程搬箱，最终落点误差仅 **`2.8 cm`**、箱体水平倾角 **`0.0°`**，放箱后机器人骨盆稳步抬升至 `0.734 m` 直立站定。

<video src="../outputs/CarryBox_sm_v6_sim2real_onboard/report_videos/tracker_v6_1500_carry.mp4" controls width="720"></video>

---

### 4.3 Stage 3 最新 Tracker 终版（510-D 机载观测，1500 轮）—— 高难度大角度原地双转身搬箱
- **视频文件**：[tracker_v6_1500_dual_turn.mp4](file:///d:/robot/rework/fusion/outputs/CarryBox_sm_v6_sim2real_onboard/report_videos/tracker_v6_1500_dual_turn.mp4)
- **汇报看点**：全长 23.2 秒（1160 步），包含“空手原地大角度转身对准箱体 → 弯腰托举起箱 → 抱箱原地大角度转身对准目标 → 弯腰平稳放置 → 直立站稳”完整高难度动作，全程零滑移、零倾倒，落点误差仅 **`2.9 cm`**。

<video src="../outputs/CarryBox_sm_v6_sim2real_onboard/report_videos/tracker_v6_1500_dual_turn.mp4" controls width="720"></video>

### 4.4 Stage 5 终版完全闭环自主搬箱（`10Hz Generator 81 轮 + 50Hz Tracker 1500 轮`，零参考轨迹）
- **直行自定义目标视频（误差 `5.0 cm`）**：[autonomous_v6_final_straight.mp4](file:///d:/robot/rework/fusion/outputs/CarryBox_sm_v6_sim2real_onboard/report_videos/autonomous_v6_final_straight.mp4)
- **斜向自定义目标视频（`+0.35 m` 横移，误差 `14.8 cm`）**：[autonomous_v6_final_diag.mp4](file:///d:/robot/rework/fusion/outputs/CarryBox_sm_v6_sim2real_onboard/report_videos/autonomous_v6_final_diag.mp4)
- **汇报看点**：完全不输入任何参考轨迹（`--mode autonomous`），仅给出初始箱位和绿色目标框位姿，机器人自主走近、V-cradle 托举搬运、平稳落地（箱体倾角 `0.0°`）、松手直立起身并触发 `is_latched` 稳态锁存（骨盆稳定在 `0.755 m`）。在额外叠加 **20ms 动作延迟 + 40ms/25Hz 机载相机 ZOH** 的真机压力测试中依然一次通关，落点误差仅 **`6.2 cm`**。

<video src="../outputs/CarryBox_sm_v6_sim2real_onboard/report_videos/autonomous_v6_final_straight.mp4" controls width="720"></video>

<video src="../outputs/CarryBox_sm_v6_sim2real_onboard/report_videos/autonomous_v6_final_diag.mp4" controls width="720"></video>

---

## 五、 版本固化与下一步工作计划

1. **正式版本固化（`v6.0-carrybox-sim2real`）**：全 5 阶段权重三件套（`refiner.pt` / `tracker.pt` / `generator_54d_v4.ckpt`）与对应代码已固定归档并记录 SHA256 指纹，详见 [RELEASE_v6.0_carrybox_sim2real.md](file:///d:/robot/rework/fusion/docs/RELEASE_v6.0_carrybox_sim2real.md)。
2. **极端大角度（≥90°）闭环专项强化**：当前直行、左右斜向、偏位长距及 20ms+40ms 真机延迟压测均一次通关；针对极端 90° 急转目标可进一步增加原地转向轨迹权重。
3. **真机部署准备**：在 Unitree G1 29-DoF 实体机上对接机载 RGB-D/AprilTag 25Hz 箱体估计与近胸盲区掌心 FK 切换逻辑，开展实机搬箱测试。

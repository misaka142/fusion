# Sim-to-Real 实物硬件配置与迁移参考手册

> **适用工程**：`fusion`（`CarryBox` 全身搬运：`Tracker` 50 Hz RL 底层跟踪 + `Generator` 2.5 Hz 54D 扩散高层规划）  
> **硬件组合**：**Unitree G1 Edu 进阶版（`G1edu-U2`，29-DoF）** + 双末端路线：**方案 A（宇树官方橡胶假手 `rubber_hand` × 2，推荐首测）** / **方案 B（BrainCo 强脑仿生灵巧手 Revo 2 触觉版 × 2）**  
> **文档状态**：🚧 **阶段性参考文档（尚未进行真机实测验证）**。本体型号与末端灵巧手核心规格均已根据采购规格截图录入；部分随箱细项（如实际算力板内存、手腕电机批次、官方橡胶假手实称质量、外部位姿源）待实物到货核验。  
> **⚠️ 安全声明**：本文档仅用于 Sim-to-Real 工程对齐与方案规划。未经本地 MuJoCo 延迟/噪声压测及吊绳保护（Gantry）分步验证，**严禁**将仿真权重直接上真机运行；若使用 **方案 B（Revo 2 灵巧手）**，还须先完成末端增重微调。

> **⚠️ 版本同步注记（2026-12-11）**：下文第 0 节记录的是早期 `v1` 候选基线（`0.31×0.31×0.34 m` / `0.6 kg`）；当前主推冻结版本已升级为 **`v6.0-carrybox-sim2real`**（箱体规格 **`0.34 × 0.30 × 0.28 m`**、标称质量 **`0.75 kg`**，稳态锁存骨盆高度门限 **`pel_z >= 0.58 m`**），全机载无码 D435i + Mid-360 方案请以 [G1_ONBOARD_VISION_LIDAR_PLAN.md](file:///d:/robot/rework/fusion/docs/G1_ONBOARD_VISION_LIDAR_PLAN.md) 为准。

---

## 0. 历史候选模型基线（`sim2real_v1_rubber_hand`，已被 `v6.0-carrybox-sim2real` 替代）

> **状态**：✅ 已完成 500 Hz MuJoCo Sim-to-Sim 基准与极限压测；🚧 **尚未进行真机实测验证**。  
> **适用硬件**：**方案 A — `G1edu-U2` (29-DoF) + 宇树官方橡胶假手 (`170 g`/只)**（冻结目录位于 [`sim2real/releases/sim2real_v1_rubber_hand/`](../sim2real/README.md)，大权重已被 `sim2real/.gitignore` 屏蔽，不提交至 GitHub）。  
> **冻结代码基线**：分支 `v2-speed-opt`，commit `af5ea4d`（冻结时间 `2026-12-07`）。

| 角色 | 文件名 | 大小 (Bytes) | SHA256 |
| :--- | :--- | :---: | :--- |
| **主推 `Tracker` (510D)** | `tracker_stand_v2.pt` | `49,231,666` | `2ca8c2dab4188079ec8885fe9a8e309a79cbbe5bccd01a62950fc17df59b7acc` |
| **主推 `Generator` (54D+EMA)** | `generator_54d_v2.ckpt` | `66,455,319` | `1d98d2082c9553ee1c5d44cd17e7c696bdd20605e68bda0eb587184d1a41fbb8` |
| **参考箱体规格** | `box_spec.json` | `351` | `a5fdba22b2e69ac802f20a6c8a79d049d34e60161850c99c7775259dbafee87d` |
| *备选 `Generator`（留存 `ckpts/`）* | *`generator_her_ft.ckpt`* | *`33,235,371`* | *`5fd3aecec845d5b63e65332f5996b55b6d7016af7b5e9b9b4192da76daf8f8cf`* |

- **关键推理参数**：`Tracker 50 Hz` / `Generator 2.5 Hz`（`interval=20`）/ `cmd_lag_steps=5` / `crossfade_steps=4` / **自由起步必须设 `init_cmd_mode="walk_guide"`**（消除 `zero_stand` 退后撤离多模态歧义）/ 真机锁存距离门限建议放宽至 `0.38 m` / **`substep_interp` 默认关闭**（它会额外引入 `~10 ms` 群延迟，仅在实测总线总延迟 `< 10 ms` 时才考虑开启；真机建议总等效延迟控在 **`≤ 15 ms`**）。
- **核心仿真验收指标**：
  - `0 ms` 50 clips：`no_fall = 92% (46/50)`、`lift = 100%`、`settle = 96%`、`latch = 84%`、`pre_err` 中位 `15.0 cm`（P25 `8.8 cm`、`≤20 cm` 占 `70%`）、`post_qvel = 0.181 rad/s`（锁存 **`0.143 rad/s`**）；
  - `20 ms (delay=1)` 20 clips：`no_fall = 85%`、`lift = 95%`、`settle = 90%`、`pre_err = 21.5 cm`、`post_qvel = 0.199 rad/s`（锁存）；
  - 自由起步 `Oblique`（`d=1.15 m`, `walk_guide`, 18 runs）：**`lift = 100% (18/18)`**、**`settle = 94.4% (17/18)`**、`no_fall = 72.2%`（`0°~90°` 为 **`86.7%`**）、`deadlock = 0%`、`post_qvel = 0.205 rad/s`；
  - 纯 5 s 零速静站：脚底倾角 **`0.75° / 0.37°`**（彻底平脚）；
  - 极限压测包络（`tracker_stand_v2 + her`, 10 clips）：`0.3 kg` `100%` 不摔、`1.2 kg` `90%` 不摔（`10.7 cm`）、`20 ms + 噪声` `90%` 不摔；**🔴 `40 ms (delay=2)` 跌至 `60%` 不摔且 `post_qvel = 3.86 rad/s` → 真机端到端控制延迟硬预算必须 `≤ 20 ms`**。

---

## 1. 实物硬件配置清单

### 1.1 宇树机器人本体：G1 Edu 进阶版（`G1edu-U2`）

> ✅ **好消息**：`G1edu-U2` 为 **29-DoF** 且属于 **Edu 系列**（具备二次开发权限），与当前 `fusion` 仿真工程的自由度与关节拓扑 **100% 匹配**。  
> 注：下表严格区分 **“规格截图已确认”** 与 **“G1 Edu 标准版公开标配参考（仍需实物到货/合同核验）”**。

| 配置项 | 当前仿真默认假设 | 实物配置 | 来源 / 核对状态 |
| :--- | :--- | :--- | :--- |
| **产品名称 / 型号** | Unitree G1 EDU (`rev_1_0`) | **G1 Edu 进阶版（型号 `G1edu-U2`）** | ✅ 截图已确认 |
| **基础功能 / 开发权限** | 支持底层 29-DoF 控制 | **具备 G1 Edu 标准版所有功能**（支持 `unitree_sdk2` 二次开发） | ✅ 截图已确认 |
| **整机本体自由度** | **29-DoF** | **29-DoF**（不含末端灵巧手） | ✅ 截图已确认（完全匹配） |
| **腿部自由度** | 12-DoF（单腿 6） | **12-DoF**（单腿 6：`hip×3, knee, ankle×2`） | ✅ 与整机 29-DoF 一致 |
| **腰部自由度** | 3-DoF（`yaw/roll/pitch`） | **3-DoF**（由标准版 1 个升级为 3 个） | ✅ 截图已确认（完全匹配） |
| **双臂自由度** | 14-DoF（单臂 7） | **14-DoF**（单臂由 5 个升级为 7 个，双臂均升级） | ✅ 截图已确认（完全匹配） |
| **整机质保** | — | **18 个月质保** | ✅ 截图已确认 |
| **机载开发算力板（PC2）** | —（仿真在 GPU 服务器运行） | 参考标配：NVIDIA Jetson Orin NX（~100 TOPS） | 🔎 公开标配参考，待实物核验 |
| **头部深度相机** | 未使用（仿真读真值位姿） | 参考标配：Intel RealSense D435i | 🔎 公开标配参考，待实物核验 |
| **头部 3D 激光雷达** | 未使用 | 参考标配：Livox Mid-360 | 🔎 公开标配参考，待实物核验 |
| **手腕 pitch/yaw 电机** | 4010（峰值 `5.0 N·m`） | 待核验实物是否为标准 4010（或升级批次） | 🔎 待查铭牌 / 宇树文档 |
| **原厂备用橡胶手** | `left/right_rubber_hand`（`170 g`/只） | 待确认随箱是否附带 | 🔎 Phase 2 首测建议优先使用 |
| **外部 6DoF 位姿源** | 真值 `obj_pos_b / obj_ori_b` | 待确认实验室是否配 OptiTrack / Vicon 动捕 | 🔎 首期强烈建议与视觉解耦 |
| **总自由度（含双手）** | 29-DoF（固定橡胶手） | **41 主动 DoF**（本体 29 + Revo 2 双手 `2×6`） | ✅ 本体与灵巧手独立通信 |

---

### 1.2 末端执行器：BrainCo 强脑仿生灵巧手 Revo 2 触觉版（含 RGB 相机）

> 以下参数直接提取自实物选配规格表（表格标注为单手规格，单台人形机器人一般选配 **2 只**，区分左右手）。

| 参数项 | 单手规格 | 双手合计 / 备注 |
| :--- | :--- | :--- |
| **型号名称** | BrainCo 强脑仿生灵巧手 Revo 2 触觉版（含 RGB 相机） | 选配左右手各 1 只 |
| **自由度 / 关节数** | **6 DoF / 11 关节** | 双手共 12 DoF / 22 关节（独立于本体 29-DoF） |
| **重量** | **`383 g`（`0.383 kg`）** | 双手 **`766 g`**（不含额外转接法兰/线束） |
| **整手握力** | **`50 N`** | — |
| **单指捏力** | **`15 N`** | — |
| **重复控制精度** | **`0.1°`** | — |
| **手部高度** | **`160 mm`（`0.160 m`）** | 中指指尖到手掌根部距离 |
| **触觉感知模态** | **压力、摩擦力、方向、接近觉** | 可用于后续闭环防滑抓握与真实接触检测 |
| **手腕 RGB 相机** | FOV `D:130° / H:120° / V:81°`，分辨率 **`1920×1080`** | 原规格表内重复印了两行；通常左右腕各 1 路广角 RGB 流 |

### 1.3 末端执行器（首测推荐）：宇树官方橡胶假手（`rubber_hand`）

> 以下参数核实自 `fusion` 工程当前使用的宇树官方 URDF（`descriptions/robots/g1/g1_29dof_rev_1_0_with_rubber_hand.urdf`）、`urdf_kinematics.py`、`scene_builder.py` 与 `hoi_task.py`；**与当前仿真模型 100% 原生匹配**（实物到货后仍建议上秤复核）。

| 参数项 | 单手规格（仿真标称） | 双手合计 / 备注 |
| :--- | :--- | :--- |
| **连杆名称** | `left_rubber_hand` / `right_rubber_hand` | 固定连接于 `wrist_yaw_link` |
| **自由度 / 通信** | **0 DoF（纯被动刚性/橡胶件）** | 无需额外 SDK、无供电/信号线束 |
| **重量** | **`170 g`（`0.170 kg`）** | 双手 **`340 g`**（实称建议确认在 `145 ~ 195 g` 内） |
| **安装原点偏置** | `(0.0415, ±0.003, 0.0) m`（左 `+` / 右 `-`） | 相对 `wrist_yaw_link` 原点 |
| **局部质心坐标** | `(0.0536, ∓0.0030, 0.0022) m`（左 `-` / 右 `+`） | 距 `wrist_yaw_link` 原点约 `0.0951 m` |
| **掌心接触中心** | `(0.1065, ∓0.019, 0.0) m`（左 `-` / 右 `+`） | 相对 `wrist_yaw_link`（`_palm_local_offset_from_wrist`） |
| **核心优势** | 耐磕碰、无精密手指/触觉膜损毁风险 | 强烈推荐作为首期上机验证末端（见 **第 5.1 节方案 A**） |

---

## 2. 仿真模型 vs 实物硬件核心差异与风险分级

从第一性原理出发，将当前 `fusion` 仿真模型（`descriptions/robots/g1/g1_29dof_rev_1_0_with_rubber_hand.urdf`）与实物 Revo 2 灵巧手逐项对照：

| 差异维度 | 仿真当前配置（源码核实） | 实物 Revo 2 硬件 | 量化偏差 | 风险等级 |
| :--- | :--- | :--- | :--- | :---: |
| **单手末端质量** | `0.170 kg`（`scene_builder.py`） | **`0.383 kg`**（含法兰/线束约 `0.42~0.45 kg`） | **`2.25×`（单手 `+213 g`，双手 `+426 g`）** | 🔴 **极高** |
| **末端质量 DR 覆盖** | `robot_mass` 仅 `(0.92, 1.08)`（`base_tracker_env_cfg.py`） | 实际单手需 `2.25× ~ 2.65×` | DR 仅覆盖 `±13.6 g`，**严重越界** | 🔴 **极高** |
| **腕部电机力矩裕度** | 4010 电机，`wrist_pitch/yaw` 上限 **`5.0 N·m`** | 手长 `160 mm`，质心前移约 `2~3 cm` | 空载静力矩增约 `+0.25 N·m`，动态冲击显著增大 | 🟠 **高** |
| **接触几何与脆弱性** | 刚性一体 `rubber_hand` 掌心托抱 | 5 指精密连杆 + 触觉阵列 | 硬撞/伸指顶箱易损毁手指或触觉膜 | 🔴 **极高** |
| **动作 / 通信延迟** | 无显式延迟随机化（`0 ms`） | 实机 DDS + 电机总线 + 推理约 `20~40 ms` | 滞后 `1~2` 个 50 Hz 控制步 | 🟠 **高** |
| **末端控制接口** | 无独立手部关节（固定连杆） | 独立 6 DoF/手 + 触觉 + 1080p RGB | 需在 29-DoF `LowCmd` 外单独对接灵巧手 SDK | 🟡 **中** |
| **搬运箱体规格** | `v6.0` 为 **`0.34 × 0.30 × 0.28 m`，`0.75 kg`**（旧 `v1` 为 `0.31×0.31×0.34 m, 0.6 kg`） | 需准备同尺寸轻质纸箱 / 泡沫箱（首测 `0.40 ~ 0.75 kg`） | 尺寸须严格匹配 `v6.0` | 🟢 **低** |

### 关键物理计算说明

1. **腕部静力矩与下垂静差（4010 `wrist_pitch_joint`）**：
   - 仿真中 `wrist_yaw_link` 到 `rubber_hand` 的固定偏置为 `(0.0415, ±0.003, 0.0) m`（`urdf_kinematics.py`），`rubber_hand` 局部质心 `x = +0.0536 m`（`scene_builder.py`），即质心距 `wrist_yaw_link` 原点约 `0.0951 m`，空载水平静力矩：
     `0.170 × 9.81 × 0.0951 ≈ 0.16 N·m`。
   - 实物 Revo 2 单手 `0.383 kg`（手高 `160 mm`），若质心距 `wrist_yaw_link` 原点约 `0.11 m`，空载水平静力矩：
     `0.383 × 9.81 × 0.11 ≈ 0.41 N·m`（较仿真增加约 **`+0.25 N·m`**）。
   - 按 `wrist_pitch` 刚度 `kp = 16.778 N·m/rad` 估算，仅手部自重就会引入约 `0.25 / 16.778 ≈ 0.015 rad`（约 `0.9°`）额外下垂静差；若叠加法兰/线束（按 `0.45 kg` 计）与 `0.6 ~ 1.2 kg` 箱体载荷（单手分担 `0.3 ~ 0.6 kg`），静态总力矩升至 `0.73 ~ 1.32 N·m`。虽然静态低于 `5.0 N·m` 峰值上限，但在快速加减速、抱箱瞬态接触或单手偏载时，**`2.25×` 末端惯量易引发腕部高频抖动、位置滞后与超调**。

2. **掌心接触中心偏移**：
   - 当前 `CarryBox` 策略依赖双掌心中下部摩擦托抱（`hoi_task.py` 中 `_palm_local_offset_from_wrist = [[0.1065, -0.019, 0.0], [0.1065, +0.019, 0.0]] m`，相对 `wrist_yaw_link`）。
   - 换装 Revo 2 后，需按官方 Revo 2 URDF 实测掌心内侧平面相对 `wrist_yaw_link` 的精确坐标并同步更新接触参考点与碰撞体。

3. **当前 `Tracker` 已启用域随机化清单（`base_tracker_env_cfg.py`）**：
   - `obj_mass`：`scale (0.5, 2.0)` `log_uniform`（即 `0.3 ~ 1.2 kg`）
   - `robot_mass`：`scale (0.92, 1.08)` `uniform`（**需针对双末端单独覆盖/增重**）
   - `robot_pd_gains`：`kp / kd` 均 `scale (0.88, 1.12)` `uniform`
   - `add_joint_default_pos`：`add (-0.01, +0.01) rad`
   - `base_com`：`torso_link` 偏移 `x: ±2.5 cm, y: ±5.0 cm, z: ±5.0 cm`
   - 物理材质摩擦与恢复系数随机化（`robot` / `obj`）

---

## 3. 29-DoF 关节映射、PD 增益与动作缩放速查表

> 所有数值核实自 `source/sugar_rl/sugar_rl/assets/robots/unitree.py`。  
> 仿真控制频率：**`50 Hz`**（`step_dt = 0.02 s`，`decimation = 4`，物理子步 `200 Hz`）。  
> PD 设计公式：`NATURAL_FREQ = 20π rad/s`（10 Hz），`DAMPING_RATIO = 2.0`，`kp = armature × ω²`，`kd = 2 × ζ × armature × ω`，`action_scale = 0.25 × effort_limit / kp`。  
> 目标关节角公式：`q_target = default_joint_pos + action_scale × action`；软关节限位因子：`soft_joint_pos_limit_factor = 0.9`。

### 3.1 按电机型号汇总参数

| 电机类型 | 对应关节 | 力矩上限 `effort` (`N·m`) | 速度上限 `vel` (`rad/s`) | 惯量 `armature` (`kg·m²`) | 刚度 `kp` (`N·m/rad`) | 阻尼 `kd` (`N·m·s/rad`) | `action_scale` (`rad`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **7520-14** | `hip_pitch`, `hip_yaw`, `waist_yaw` | `88.0` | `32.0` | `0.010178` | `40.179` | `2.558` | `0.5475` |
| **7520-22** | `hip_roll`, `knee` | `139.0` | `20.0` | `0.025102` | `99.098` | `6.309` | `0.3507` |
| **双 5020 并联** | `ankle_pitch`, `ankle_roll`, `waist_roll`, `waist_pitch` | `50.0` | `37.0` | `0.007219` | `28.501` | `1.814` | `0.4386` |
| **5020** | `shoulder_pitch/roll/yaw`, `elbow`, `wrist_roll` | `25.0` | `37.0` | `0.003610` | `14.251` | `0.907` | `0.4386` |
| **4010** | `wrist_pitch`, `wrist_yaw` | **`5.0`** | `22.0` | `0.004250` | `16.778` | `1.068` | `0.0745` |

### 3.2 `unitree_sdk2` 29-DoF 关节顺序（`joint_sdk_names` 0..28）与默认站姿

> **⚠️ 索引置换警告**：**IsaacLab 内部关节序（BFS 树遍历序）与 `unitree_sdk2` 顺序（下表 0..28）不一致！** 真机部署时，读取观测前必须执行 `sdk_to_policy` 置换，下发 `LowCmd` 前必须执行 `policy_to_sdk` 逆置换，并在悬空状态下逐关节微幅点动验证。

默认初始基座高度：`init_state.pos = (0.0, 0.0, 0.76) m`（其余未标注非零角的关节 `default_joint_pos = 0.0 rad`）：

| SDK 索引 | 关节名称 | 分组 | 电机类型 | 默认角 `default_pos` (`rad`) |
| :---: | :--- | :--- | :--- | :---: |
| `0` | `left_hip_pitch_joint` | 左腿 | 7520-14 | **`-0.312`** |
| `1` | `left_hip_roll_joint` | 左腿 | 7520-22 | `0.0` |
| `2` | `left_hip_yaw_joint` | 左腿 | 7520-14 | `0.0` |
| `3` | `left_knee_joint` | 左腿 | 7520-22 | **`+0.669`** |
| `4` | `left_ankle_pitch_joint` | 左腿 | 双 5020 并联 | **`-0.363`** |
| `5` | `left_ankle_roll_joint` | 左腿 | 双 5020 并联 | `0.0` |
| `6` | `right_hip_pitch_joint` | 右腿 | 7520-14 | **`-0.312`** |
| `7` | `right_hip_roll_joint` | 右腿 | 7520-22 | `0.0` |
| `8` | `right_hip_yaw_joint` | 右腿 | 7520-14 | `0.0` |
| `9` | `right_knee_joint` | 右腿 | 7520-22 | **`+0.669`** |
| `10` | `right_ankle_pitch_joint` | 右腿 | 双 5020 并联 | **`-0.363`** |
| `11` | `right_ankle_roll_joint` | 右腿 | 双 5020 并联 | `0.0` |
| `12` | `waist_yaw_joint` | 腰部 | 7520-14 | `0.0` |
| `13` | `waist_roll_joint` | 腰部 | 双 5020 并联 | `0.0` |
| `14` | `waist_pitch_joint` | 腰部 | 双 5020 并联 | `0.0` |
| `15` | `left_shoulder_pitch_joint` | 左臂 | 5020 | **`+0.200`** |
| `16` | `left_shoulder_roll_joint` | 左臂 | 5020 | **`+0.200`** |
| `17` | `left_shoulder_yaw_joint` | 左臂 | 5020 | `0.0` |
| `18` | `left_elbow_joint` | 左臂 | 5020 | **`+0.600`** |
| `19` | `left_wrist_roll_joint` | 左臂 | 5020 | `0.0` |
| `20` | `left_wrist_pitch_joint` | 左臂 | 4010 | `0.0` |
| `21` | `left_wrist_yaw_joint` | 左臂 | 4010 | `0.0` |
| `22` | `right_shoulder_pitch_joint` | 右臂 | 5020 | **`+0.200`** |
| `23` | `right_shoulder_roll_joint` | 右臂 | 5020 | **`-0.200`** |
| `24` | `right_shoulder_yaw_joint` | 右臂 | 5020 | `0.0` |
| `25` | `right_elbow_joint` | 右臂 | 5020 | **`+0.600`** |
| `26` | `right_wrist_roll_joint` | 右臂 | 5020 | `0.0` |
| `27` | `right_wrist_pitch_joint` | 右臂 | 4010 | `0.0` |
| `28` | `right_wrist_yaw_joint` | 右臂 | 4010 | `0.0` |

> 注：BrainCo Revo 2 的 `2 × 6 = 12` 个灵巧手自由度**不在**上述 0..28 数组内，由独立灵巧手 SDK / DDS 话题控制。

### 3.3 观测空间与坐标系对齐（源码核实）

好消息是，当前 `Tracker`（510D）与 `Generator`（54D）的推理观测**均不依赖**真机难以直测的 `base_lin_vel`（仅 Privileged Critic 890D 使用），但 **IMU 与物体位姿位于不同连杆坐标系下**，真机部署时切勿混用：

| 模块 | 观测项 | 维度 | 参考坐标系（源码核实） | 真机数据来源 |
| :--- | :--- | :---: | :--- | :--- |
| **Tracker (510D)** | `ref_cmd_36`（`q_ref(29) + v_ref(3) + w_ref(3) + contact(1)`） | `36` | 参考指令 | `Generator` 异步输出 |
| **Tracker (510D)** | `base_ang_vel`（5 帧历史） | `15` | **`pelvis`**（`hoi_task.py` L722–728） | `unitree_sdk2` 主 IMU（`LowState.imu_state`） |
| **Tracker (510D)** | `project_gravity`（5 帧历史） | `15` | **`pelvis`**（`observations.py` L723–727） | `unitree_sdk2` 主 IMU 姿态解算 |
| **Tracker (510D)** | `joint_pos_rel / joint_vel_rel / last_action`（各 5 帧） | `435` | 关节空间（Policy 序） | 电机编码器（需 `sdk_to_policy` 置换） |
| **Tracker (510D)** | `obj_pos_b / obj_ori_b (rot6d)` | `9` | **`torso_link`**（`hoi_task.py` L279, L803–804） | 动捕 / 视觉（⚠️ **须经 3 轴腰部 FK** 或直接标定在 `torso_link`） |
| **Generator (54D)** | `obj_pos_b, obj_ori_b, target_obj_pos_b, target_obj_ori_b, last_command` | `54` | 相对机身 / 历史命令 | 动捕/视觉 + `last_command` 缓存（`policy_runner.py` L841–849） |

---

## 4. `fusion` 代码修改审计清单（按优先级分级）

针对 **`G1edu-U2 (29-DoF)` + `BrainCo Revo 2`** 组合，核对当前代码库后分为三类：

### 4.1 无需修改（直接复用，勿打断当前 Stage 8B 训练）
- **29-DoF 本体拓扑与关节定义**：`unitree.py`、`joint_sdk_names`（0..28）、`G1_29DOF_SDK_JOINT_NAMES` 与 `G1edu-U2` 完全一致。
- **`Refiner`（`refiner.pt`）与 54D `Generator`（当前 Stage 8B）**：`Generator` 输出高层运动学参考指令，不直接输出力矩，无需因为换装 Revo 2 推倒重训；**建议正常跑完 Stage 8B**。
- **网络观测维度与结构**：510D `Tracker` 与 54D `Generator` 均为真机可观测输入（无 `base_lin_vel` 泄漏）。

### 4.2 上真机前必须修改的代码（对应文件与行号）

| 优先级 | 修改项 | 涉及文件 / 位置 | 具体修改内容 | 备注 |
| :---: | :--- | :--- | :--- | :--- |
| 🔴 **必改** | **末端质量 DR 增重（Revo 2 `383 g`）** | `source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_tracker/base_tracker_env_cfg.py`（L357–367） | 现有 `robot_mass` 对全身统一 `(0.92, 1.08)`，对 `170 g` 橡胶手仅覆盖 `±13.6 g`。需为 `left/right_rubber_hand` 单独新增 `mass_distribution_params=(0.35, 0.50)`（`operation="abs"`）与质心前移 `2~3 cm`，开启 `recompute_inertia=True`，基于 `tracker_stand_ft.pt` 短程微调 | 若 Phase 2 首测先拆换原厂橡胶手，可暂缓 |
| 🔴 **必改** | **替换 Revo 2 URDF（标准方案）** | `descriptions/robots/g1/`、`unitree.py`（L114）、`urdf_kinematics.py`（L75–193）、`hoi_task.py`（L281–286）、`env_bridge.py`（L79–82） | 当前仅含 `g1_29dof_rev_1_0_with_rubber_hand.urdf`（无 Revo 2 URDF）。接入官方 G1+Revo 2 URDF（锁定手指为托抱手型）时，需同步更新 `asset_path`、掌心偏置 `_palm_local_offset_from_wrist` 及允许接触连杆白名单 | `meshes/` 中存在 `*_5010.STL` 与普通手腕壳件，需核对实物手腕电机是否为 4010 |
| 🔴 **必改** | **MuJoCo 末端质量同步** | `scripts/sim2sim/scene_builder.py`（L95, L103） | `left/right_rubber_hand` 当前硬编码 `0.170 kg`，改为可配置参数并在压测时设为 `0.383~0.45 kg` | 用于上机前 Sim2Sim 抗重验证 |
| 🟠 **必改** | **动作 / 通信延迟随机化** | `Tracker` 训练动作链路 + `scripts/sim2sim/policy_runner.py` | 加入 `1~2` 步（`20~40 ms`）动作延迟 FIFO 队列与实机量级位姿/IMU 噪声 | 当前仿真为 `0 ms` 理想无延迟 |
| 🔴 **新增** | **真机部署模块（`scripts/sim2real/`）** | 仓库新建 `scripts/sim2real/`（当前仅有 `sim2sim/`） | 对接 `unitree_sdk2`（50 Hz `LowState/LowCmd` + 索引置换）、`pelvis → torso_link` 3 轴腰部 FK、50 Hz `Tracker`（ONNX/TRT）与 2.5 Hz `Generator` 双线程异步、BrainCo Revo 2 独立固定手型锁定、软件急停/阻尼护栏 | — |
| 🟡 **适配** | **稳态锁存高度判据** | 参考 `scripts/sim2sim/policy_runner.py`（L1218–1235） | `pel_z >= 0.58` 与 `max_ankle_z <= 0.085` 依赖仿真世界系高度；真机无动捕测高度时，须改为基于支撑腿 FK 的相对高度 | — |

### 4.3 进阶可选修改（Phase 3，基础搬运跑通后）
- 接入 Revo 2 **触觉数据**（压力/摩擦力/方向/接近觉）：推荐采用 **解耦式外环规则控制（零重训）**，驱动独立手部防滑/限力闭环与真机稳态锁存状态机（详见 **第 6 节**；⚠️ **严禁**直接覆盖送入策略网络的 `ref_cmd_36[35]`）；
- 接入 **双腕 1080p 广角 RGB 相机**（结合头部 D435i / Mid-360）实现近场箱体 6DoF 位姿估计，摆脱外部动捕依赖。

---

## 5. 分阶段 Sim-to-Real 迁移路线图（双末端方案）

强烈建议按 **「先方案 A（官方橡胶假手）跑通真机全链路 → 再切换方案 B（Revo 2 灵巧手）」** 推进，将本体控制/通信/位姿排查与灵巧手动力学/护指风险彻底解耦：

| 对比维度 | 方案 A：宇树官方橡胶假手（`rubber_hand`） | 方案 B：BrainCo Revo 2 触觉版灵巧手 |
| :--- | :--- | :--- |
| **总主动自由度** | **29-DoF**（仅本体） | **41-DoF**（本体 29 + 双手 `2×6`） |
| **单手质量** | **`0.170 kg`**（与仿真一致） | **`0.383 kg`**（仿真 `2.25×`，含法兰约 `0.42~0.45 kg`） |
| **替换 URDF / 增重微调** | **不需要**（原生匹配） | **必须**（增重至 `0.35~0.50 kg` 后微调 `Tracker`） |
| **动作延迟微调** | 先在 MuJoCo 测 `20~40 ms` 延迟，扛得住则**零重训** | 与末端增重合并做一次 `Tracker` 微调 |
| **独立手部 SDK / 线程** | **不需要**（双线程即可） | **需要**（三线程，见第 6 节） |
| **硬撞损毁风险** | **极低**（耐摔耐碰） | **高**（精密 5 指连杆 + 触觉膜） |
| **适用阶段** | ✅ **首期上机首选 / 真机 Baseline** | 进阶搬运（防滑增压 + 双腕近距视觉） |

---

### 5.1 方案 A：宇树官方橡胶假手（`rubber_hand`）快速落地路线（推荐首测）

> **核心目标**：以最小改动量复用当前 `fusion` 模型（`tracker_stand_ft.pt` + Stage 8B `54D Generator`），在**不改 URDF、不接灵巧手 SDK、大概率零重训**的前提下，最快跑通 `G1edu-U2` 真机 `CarryBox` 闭环。

#### A.1 省掉的工作 vs 仍需完成的工作

- **可直接省掉（不动源码/资产）**：
  - 不改 `g1_29dof_rev_1_0_with_rubber_hand.urdf`、`unitree.py`、`urdf_kinematics.py`；
  - 不改 `base_tracker_env_cfg.py` 的末端质量 DR（`0.170 kg` 原生对齐，`robot_mass` `(0.92, 1.08)` 正常覆盖）；
  - 不改 `hoi_task.py` 的 `_palm_local_offset_from_wrist` 与 `scene_builder.py` 的手部质量；
  - 不改 `Refiner` 与 Stage 8B `54D Generator`；不写灵巧手控制与触觉代码。
- **仍需完成（所有真机通用）**：
  - 🔴 **必须新建** `scripts/sim2real/` 真机部署脚本（对接 `unitree_sdk2`、索引置换、`torso_link` FK、双线程异步、安全护栏）；
  - 🟠 **门控检查** 本地 MuJoCo `20~40 ms` 延迟与噪声压测（仅当现有权重扛不住延迟抖动时，才短程微调 `Tracker`）；
  - 🟢 **实物核验** 假手称重、掌心摩擦、手腕 4010 电机型号与箱体尺寸质量。

#### A.2 硬件装配与上机前物理复核
1. **换装与紧固**：按宇树官方手册拆下灵巧手（妥善封存并保护手腕线束接口，避免悬空晃动），将原厂 `left/right_rubber_hand` 紧固安装至 `wrist_yaw_link` 法兰（注意区分左右手及掌心朝内方向）。
2. **称重与尺寸核对**：
   - 单手实称重量在 **`145 ~ 195 g`**（标称 `170 g ± 15%`）内可直接复用当前模型；
   - 测量 `wrist_yaw` 旋转中心到掌心内侧托抱面的轴向距离，确认接近 **`10.6 cm`**（误差 `≤ 1.5 cm`）；
   - *若使用非原厂/自制假手且单手 `> 250 g` 或长度差 `> 2 cm`，请按第 5.2 节 Phase 0 做末端参数对齐微调。*
3. **掌心防滑处理（强烈建议）**：`rubber_hand` 靠双掌夹持静摩擦托举纸箱；若实物假手表面偏硬偏滑（或纸箱覆膜光滑），在双掌心内侧贴一层 **`1 ~ 2 mm` 薄硅胶/EVA 防滑垫**（单侧增重 `< 10 g`，可忽略不计，但抗滑效果显著）。
4. **测试箱体准备**：按 `v6.0` 规格准备 **`0.34 × 0.30 × 0.28 m`**（误差尽量 `≤ 1 cm`），首测梯度质量 **`0.40 kg`（空纸箱）→ `0.75 kg`（标称配重）**（`1.00 kg` 需先在 MuJoCo `--obj_mass_kg 1.0` 压测通过）；配重物固定在箱底中心，防止搬运中滚动偏移质心。

#### A.3 四步极简实施流程

1. **Step A1 — 本地 MuJoCo 延迟与噪声门控测试（决定是否零重训）**
   - 在 `scripts/sim2sim/policy_runner.py` 中对 `tracker_stand_ft.pt` + Stage 8B `54D Generator` 施加 **`1 ~ 2` 步（`20 ~ 40 ms`）动作延迟 FIFO**，并叠加实机量级观测噪声（IMU 角速度、关节角/速、箱体位姿 `±1~2 cm` / `±2~3°`）。
   - **通过标准**：纯静站 5 s 无踮脚/不自激漂移；连续搬运成功率与终态位置误差满足预期。
   - **分支决策**：
     - ✅ **通过** → **零重训！** 直接将 `Tracker` 导出为 ONNX / TensorRT FP16，进入 Step A2；
     - ❌ **出现明显踝/腕高频抖动或摔倒** → 仅在 `Tracker` 训练链路补加 `1 ~ 2` 步动作延迟随机化，基于 `tracker_stand_ft.pt` 短程微调（服务器训练命令须经 `trainreg run -- ...` 启动），不必动 URDF 和质量。

2. **Step A2 — 最小双线程真机部署栈（`scripts/sim2real/`）**
   - 无需手部控制线程，仅需 **4 个极简模块**（遵循 KISS 原则，后续升级方案 B 时 100% 复用）：
     - `sdk_bridge.py`：封装 `unitree_sdk2` 29-DoF `LowState` 订阅与 `LowCmd` 50 Hz 发布，内置 `sdk_to_policy` / `policy_to_sdk` 索引置换（映射自第 3.2 节 `0..28` 表）及 `unitree.py` 精确 `kp / kd`。
     - `pose_source.py`：接入外部动捕（OptiTrack / Vicon，首期强烈推荐）或头部 D435i 视觉，输出箱体相对 **`torso_link`** 的 `obj_pos_b / obj_ori_b (rot6d)` 与 `target_obj_pos_b / target_obj_ori_b`（⚠️ 记住：`pelvis` 主 IMU 与 `torso_link` 之间隔着 `waist_yaw/roll/pitch` 3 个腰关节，必须经腰部 FK 或直接标定刚体/相机到 `torso_link`）。
     - `safety_guard.py`：上电 `2 ~ 3 s` 余弦插值平滑起身至 `default_joint_pos`；**非对称姿态保护**（侧倾 `|Roll| > 45°`、后仰 `Pitch < -35°`、前倾 `Pitch > 95°` 或骨盆相对支撑脚高度 `< 0.45 m` 立即切安全阻尼 `kp = 0`，**禁止用对称 `40°` 截断**，因为正常弯腰捡地箱 `pelvis` 前倾达 `70°~85°`）；关节软限位 `0.9×`；`LowState > 40 ms` 或位姿 `> 200 ms` 丢帧看门狗；软件急停钩子。
     - `deploy_rubber_hand.py`：主入口——拉起 **2.5 Hz `Generator` 异步线程**（双缓冲轨迹 + `gen_plan_step` 相位）与 **50 Hz `Tracker` 硬实时主循环**（目标推理 `< 2 ms`）+ 稳态锁存 + 高频 `.npz / csv` 日志落盘。
   - **稳态锁存适配（无动捕高度时）**：迁移 `scripts/sim2sim/policy_runner.py`（L1218–1235）时，`pel_z >= 0.58` 与 `max_ankle_z <= 0.085` 若无全局世界系高度，改为通过双腿 FK 估算 `pelvis` 与双脚踝相对支撑脚底面的高度；释放判据沿用 `contact_val < 0.25` 叠加箱体落地静止（`obj_speed < 0.06 m/s`）。

3. **Step A3 — 吊绳保护（Gantry）四级上机验证**
   - **Level 1（悬空点动）**：双脚离地，用极低增益（如 `0.2× kp`）逐关节确认 `0..28` 索引、正负转向与 `default_joint_pos` 姿态完全正确；手动触发倾角/丢帧护栏验证切阻尼生效。
   - **Level 2（静态零速站立）**：轻放落地（吊绳保持松弛可随时兜底），给零速参考指令仅跑 `Tracker`，观察 `30 s` 确认无踮脚、无踝关节振荡、4010 手腕无异常发热或下垂。
   - **Level 3（空手闭环行走）**：小幅平滑移动目标点（不放箱子），验证起步、转弯、停稳锁存与平滑回对称 `default_joint_pos`。
   - **Level 4（梯度负重搬运）**：`0.35 kg` 空纸箱 → `0.60 kg` 标称纸箱 → `0.80 ~ 1.00 kg` 进阶纸箱；由近距直搬（`0.5 m`）逐步扩展到带转向/侧移的 `1.0 ~ 1.5 m` 搬运。

4. **Step A4 — 退出条件（何时升级至方案 B：Revo 2）**
   同时满足以下 4 项即可认定本体 Sim-to-Real 闭环已稳定，可安全切换至方案 B（换装 Revo 2）：
   - [ ] 静态站立 `≥ 30 s` 无踮脚、脚踝无周期性抬起或自激抖动；
   - [ ] 标称 `0.6 kg` 纸箱连续搬运成功率稳定（如 `≥ 8/10` 次无摔倒、无掉箱）；
   - [ ] 50 Hz 控制循环无严重超期（`Tracker` `< 2 ms`，DDS 周期抖动可控），`Generator` 异步不阻塞主环；
   - [ ] 完整日志（`LowState / LowCmd / action / IMU / obj_pose / cmd_36`）可离线回放复盘。

#### A.4 官方橡胶假手高频问题排障速查

| 实机现象 | 最可能根因 | 优先排查 / 解决手段 |
| :--- | :--- | :--- |
| **夹住箱子但抬起时滑落** | 掌心橡胶/纸箱摩擦系数不足，或箱体比 `0.31 m` 偏窄 | 掌心贴薄硅胶/EVA 防滑垫；复核箱体宽度确为 `0.31 m`；先降重至 `0.35~0.45 kg` 验证 |
| **手掌总是偏前/偏后夹空** | `obj_pos_b` 外参标定误差，或漏算 `pelvis → torso_link` 3 轴腰部 FK | 弯腰/转腰状态下静态核对 `obj_pos_b` 读数是否与卷尺实测一致 |
| **落地站立踝/腕高频抖动** | 实机 DDS + 电机延迟超出 `0 ms` 训练假设，或 `kd` 偏小/编码器噪声 | 核实总线往返延迟；若 `> 20 ms`，按 Step A1 补 `1~2` 步延迟随机化短程微调 `Tracker` |
| **放下箱子后不锁存 / 提前锁存** | `rest_obj_z` 标定偏差或无触觉仅靠 `contact_val` 抖动 | 实测地面静止 `rest_obj_z` 偏置；适当放宽 `obj_z` 容差（如 `+0.04 m`）或增大 `settle_counter` 防抖帧数 |

---

### 5.2 方案 B：BrainCo Revo 2 灵巧手进阶迁移路线

> 在方案 A 跑通（或确认无橡胶假手必须直接上 Revo 2）后，按以下 4 个阶段推进：

#### Phase 0：仿真侧硬件对齐与抗延迟补齐（上机前必做）
1. **末端质量与惯量对齐**：
   - **快速方案**：在 `Tracker` 域随机化中为 `left/right_rubber_hand` 单独设置质量随机化至 **`0.35 ~ 0.50 kg`**（覆盖 `0.383 kg` 裸手及法兰/线束），同步前移质心 `2~3 cm` 并开启 `recompute_inertia=True`，基于 `tracker_stand_ft.pt` 短程微调。
   - **标准方案**：获取宇树/强脑官方 **G1 + Revo 2 URDF**（锁定 6 DoF 手指为固定托抱姿态），替换碰撞体与精确惯量张量，更新 `_palm_local_offset_from_wrist` 后微调 `Tracker`（若已用服务器训练，训练命令须按项目规范经 `trainreg run -- ...` 启动）。
2. **动作 / 通信延迟随机化**：
   - 在 `Tracker` 训练与 MuJoCo Sim2Sim 验证中加入 **`1 ~ 2` 步（`20 ~ 40 ms`）动作延迟缓冲**，并对 IMU 角速度、关节角/角速度、箱体 6DoF 位姿注入实机量级噪声（如位置 `±1~2 cm`、姿态 `±2~3°`）。
3. **MuJoCo 压测验收**：
   - 在 `0.383 ~ 0.45 kg` 末端质量 + `40 ms` 延迟 + 传感器噪声下，确认静站不踮脚、不漂移，连续搬运成功率与终态误差达标后再进入实机环节。

#### Phase 1：双线程异步部署架构与安全护栏（与方案 A 共享本体框架）
当前分层策略的两层推理耗时差异显著，**禁止**在同一控制循环内同步阻塞调用扩散模型：

```text
┌──────────────────────────────────────────────────────────┐
│ 低频规划进程 / 线程（2.5 Hz，每 20 步 / 400 ms 触发）       │
│  - 54D Generator（DDIM 16 步，目标耗时 30~80 ms）          │
│  - 输入：本体/箱体相对观测 + target_obj_pos_b              │
│  - 写入双缓冲共享轨迹（带时间戳与 gen_plan_step 相位）      │
└──────────────────────────┬───────────────────────────────┘
                           │ 无锁 / 原子指针切换
                           ▼
┌──────────────────────────────────────────────────────────┐
│ 高频控制进程 / 线程（50 Hz 硬实时，周期 20 ms）             │
│  - Tracker（导出 ONNX / TensorRT FP16，目标耗时 < 2 ms）   │
│  - 索引置换（SDK ↔ Policy）+ 动作裁剪 + 稳态回 default_pos │
│  - 安全守护（倾角 / 越限 / 超时 / 急停）→ 下发 LowCmd       │
└──────────────────────────────────────────────────────────┘
```

**必配软件安全护栏**：
- **非对称姿态保护**：因正常弯腰捡地箱（`z = 0.17 m`）时 `pelvis` 前倾角可达 **`70° ~ 85°`**，**严禁**对前倾使用 `40°` 对称截断；改为 **侧倾 `|Roll| > 45°`、后仰 `Pitch < -35°`、前倾 `Pitch > 95°` 或骨盆相对支撑脚 FK 高度 `< 0.45 m`** 时立即切断策略输出并切安全阻尼模式（`kp = 0`, 适度 `kd`）。
- **关节软限位与力矩限幅**：所有关节指令裁剪在 `0.9 × joint_limit` 内；腕部 `wrist_pitch/yaw` 建议初期额外收紧力矩与角速度软上限，防止高速甩手损坏 Revo 2。
- **看门狗（Watchdog）**：`LowState` 超时（如 `> 40 ms`）或动捕位姿丢帧超时（如 `> 200 ms`）时，高层禁止继续推进目标并触发平稳减速/锁存。
- **平滑过渡**：上电切入策略前，用 `2 ~ 3 s` 线性/余弦插值把关节从当前角平滑拉至 `default_joint_pos`，严禁阶跃跳变。

#### Phase 2：吊绳保护（Gantry）分步上机
1. **Step 2.1 悬空验证**：机器人在吊架上双脚离地，先以极低增益测试 29 个关节索引、转向与 `default_joint_pos` 姿态完全正确。
2. **Step 2.2 静态零速站立**：轻放落地（保持吊绳松弛可随时兜底），仅运行 `Tracker` 零速站立，核实无踮脚、无踝关节自激振荡、腕部无明显下垂。
3. **Step 2.3 空手慢走**：给小幅平滑参考指令验证步态切换与停稳锁存。
4. **Step 2.4 护指搬运测试（带 Revo 2）**：
   - 必须先将 Revo 2 独立锁定为**半张微弧/五指并拢的保护性固定托抱手型**（避免指尖前伸硬顶箱体），可在箱体接触面加贴薄 EVA 防滑泡棉缓冲，并随时监控 4010 腕部电机电流与温度。
   - 初期位姿源强烈建议使用**外部动捕（OptiTrack / Vicon）**，将“控制 Sim2Real”与“感知 Sim2Real”解耦排查。

#### Phase 3：发挥 Revo 2 触觉与双腕相机优势（进阶演进）
在基础托抱稳定后，可逐步解锁 Revo 2 的高价值硬件能力：
- **触觉闭环防滑（推荐方案一，零重训）**：读取 Revo 2 的**压力、摩擦力、方向、接近觉**信号，通过独立外环 FSM 控制器实现柔顺贴合、滑移增压、过载泄力与真实脱手确认（具体实现方案见 **第 6 节**）。
- **双腕视觉近距感知**：利用双手腕自带的 **1920×1080、`130°` 广角 RGB 相机**（覆盖抱箱时头部相机极易被双臂/胸口遮挡的近场盲区），做箱体 AprilTag / 6DoF 位姿融合估计或近距离视觉伺服，逐步摆脱对外部动捕的依赖。

---

## 6. Revo 2 触觉接入具体方案（推荐：解耦式外环规则控制 / 零重训）

> **⚠️ 声明**：本节为工程设计方案，所有力/滑移/时间阈值均为**初始保守参考占位值**（**未经真机实测验证**），上机前必须按 BrainCo Revo 2 实机 SDK 量纲与目标纸箱完成台架标定。

### 6.1 方案选型与两条硬红线

| 接入方案 | 是否重训模型 | 结论 |
| :--- | :---: | :--- |
| **方案一：解耦式外环手部控制 + 状态机** | **否** | ✅ **当前推荐首选**（规避触觉仿真失真、可调、护手） |
| 方案二：用触觉直接覆盖 `ref_cmd_36[35]` | 否 | ❌ **禁止**（`ref_cmd_36[35]` 是目标意图，不是实测接触） |
| 方案三：触觉端到端输入神经网络 | **是** | ⏳ 仅作后续科研进阶（需先跑通方案一 Baseline） |

**两条硬红线**：
1. **本体策略零触觉输入、零重训**：54D `Generator` 与 510D `Tracker` 的网络结构与输入观测保持不变（注：Phase 0 的 `383 g` 末端增重与 `20~40 ms` 延迟微调属于动力学对齐，不属于触觉重训）。
2. **严禁反向污染网络输入**：`Revo2TactileController` 仅**单向只读** `contact_intent = ref_cmd_36[35]`，**严禁**修改送入 `Tracker` 的 `ref_cmd_36[35]` 或送入 `Generator` 的 `last_command[35]`，防止分布偏移。

### 6.2 三线程解耦架构

```text
┌─────────────────────────────────────────────────────────────┐
│ Generator 线程（2.5 Hz）                                     │
│  输出 ref_cmd_36 ──► [0:36] 送 Tracker                       │
│                  └──► [35] contact_intent（单向只读）         │
└───────────────────────────────┬─────────────────────────────┘
                                │
        ┌───────────────────────┴───────────────────────┐
        ▼                                               ▼
┌──────────────────────────────┐  ┌──────────────────────────────────────┐
│ Tracker 线程（50 Hz 硬实时）  │  │ Revo2TactileController（50 Hz 独立）  │
│ - 控制本体 29-DoF LowCmd      │  │ - 输入：contact_intent + 双手触觉流   │
│ - 不直接读取触觉信号          │  │ - 输出：左右 Revo 2 各 6-DoF 目标角   │
│ - 稳态锁存读取只读布尔状态 ◄──┼──┤ - 状态：hand_in_contact / overforce   │
└──────────────────────────────┘  └──────────────────────────────────────┘
```

### 6.3 触觉信号预处理（左右手独立）

1. **开机空载去皮（Tare）**：上电悬空无接触状态下采集 `1.0 s`（50 帧）均值作为零点偏置，后续每帧减去零偏并截断负值。
2. **一阶低通滤波（EMA）**：对压力、摩擦力、接近觉分别做 `y_t = α · x_t + (1 - α) · y_{t-1}`（建议 `α ∈ [0.25, 0.35]`），抑制瞬态毛刺。
3. **聚合 4 个物理标量（每只手）**：
   - `p_prox`：近距接近觉强度（取手掌/手指内侧最大值）；
   - `F_n`：单手总法向压力（掌 + 五指内侧有效通道求和）；另取单指峰值 `F_n_max` 用于护指限幅；
   - `F_t`：单手总切向摩擦力幅值；若有方向矢量，投影到“箱体向下滑移方向”得 `F_t_down`；
   - `slip_idx`：无量纲滑移趋势指标 `F_t / (F_n + ε)`（`ε = 0.5 N` 防除零），可辅以切向力瞬时抖动 `|ΔF_t|` 判别微滑移。

### 6.4 五状态有限状态机（FSM）+ 全局过载抢占

左右手各自独立运行以下 FSM（避免单手先碰到箱子时另一只手提前锁死）：

| 状态 | 进入条件 | 控制动作（6-DoF 目标手型 / 力控） | 退出 / 降级条件 |
| :--- | :--- | :--- | :--- |
| **`OPEN_GUARD`**（护指预备） | 初始状态；或 `RELEASE` 完成 | 保持预设 **半张微弧、五指并拢** 保护手型 `q_guard`（指尖略微内收，防前伸硬顶箱体） | `contact_intent ≥ 0.50` 持续 `≥ 3` 帧（`60 ms`）→ `PRE_CLOSE` |
| **`PRE_CLOSE`**（接近贴合） | 收到稳定抓取意图 | 以慢速步进 `v_close` 从 `q_guard` 向托抱手型 `q_wrap` 闭合；若 `p_prox ≥ P_near` 则降速至 `0.5 × v_close` 柔顺靠近 | `F_n ≥ F_touch` 持续 `≥ 2` 帧 → `HOLD_REGULATE`；或 `contact_intent < 0.25` 持续 `≥ 5` 帧 → `RELEASE` |
| **`HOLD_REGULATE`**（恒力托抱） | 触觉确认真实接触 | 导纳 / 积分微调闭合量 `u ∈ [0, 1]`：`u += k_f · (F_target - F_n)`（带死区 `±F_deadband` 与步长限幅），保持轻柔贴合不压扁纸箱 | 检测到滑移（`slip_idx > μ_warn` 且 `F_t_down > F_t_min` 持续 `≥ 3` 帧）→ `SLIP_BOOST`；释放意图 → `RELEASE` |
| **`SLIP_BOOST`**（防滑增压） | 托抱中出现滑移趋势 | 按固定步长上调目标压力：`F_target = min(F_target + ΔF_boost, F_max_safe)`，继续执行恒力闭环 | 滑移指标回落至 `< 0.8 × μ_warn` 并稳定 `≥ 0.5 s` → 回到 `HOLD_REGULATE`（**保持**已上调的 `F_target` 直至 `RELEASE` 复位，防中途松手二次打滑）；释放意图 → `RELEASE` |
| **`RELEASE`**（平稳释放） | `contact_intent < 0.25` 持续 `≥ 5` 帧（`100 ms`） | 在 `~0.30 s`（15 帧）内平滑插值退回 `q_guard`，复位 `F_target = F_base` | 回到 `q_guard` 且 `F_n < F_release` 持续 `≥ 3` 帧 → `OPEN_GUARD` |
| **`OVERFORCE_YIELD`**（全局抢占） | **任意状态**下 `F_n_max > F_finger_limit` 或 `F_n > F_hand_limit` | 立即反向微张泄力（`u -= Δu_yield`）并记录告警日志，保护触觉膜与连杆 | 压力回落至安全阈值的 `70%` 以下并稳定 `≥ 0.2 s` 后恢复 `HOLD_REGULATE` 或 `OPEN_GUARD` |

**通信丢帧降级（Fail-Safe）**：若单手触觉数据超时 `> 100 ms`（5 帧），**立即冻结当前手型 `u`、禁止继续闭合加力**，并上报告警；若同时收到 `RELEASE` 意图仍允许安全张开回 `q_guard`。

### 6.5 初始保守参考阈值表（针对 `0.6 kg` 瓦楞纸箱，待实物标定）

> 参考硬件极限：Revo 2 整手握力 `50 N`、单指捏力 `15 N`、重复精度 `0.1°`。对 `0.6 kg` 纸箱（单手需承受切向静摩擦约 `3 ~ 6 N`）初期**严禁**接近硬件极限：

| 参数 | 含义 | 建议初始保守值 | 标定 / 调节原则 |
| :--- | :--- | :---: | :--- |
| `F_touch` | 确认接触法向力阈值 | `1.0 ~ 1.5 N` | 必须明显大于空载去皮后的噪声峰值（`≥ 3×` 噪声） |
| `F_release` | 确认脱手法向力阈值 | `0.5 N` | 小于 `F_touch`（形成滞回区间，防 0/1 抖动） |
| `F_base` | 默认托抱目标法向力 | `4.0 ~ 6.0 N` | 轻抱不压凹纸箱为宜；箱重增至 `1.2 kg` 时可相应提高 |
| `F_deadband` | 恒力控制死区 | `±0.5 N` | 消除传感器微噪引起的手指持续高频微动 |
| `ΔF_boost` | 每次滑移增压步长 | `+1.5 ~ 2.0 N` | 宁小勿大，避免瞬间捏爆轻质纸箱 |
| `F_max_safe` | 整手允许最大目标力 | `15.0 N` | 远低于 `50 N` 极限与纸箱压溃力 |
| `F_finger_limit` | 单指过载泄力阈值 | `6.0 ~ 8.0 N` | 低于单指 `15 N` 捏力极限，优先保护指尖触觉膜 |
| `F_hand_limit` | 整手过载泄力阈值 | `22.0 N` | 撞击桌子/箱角时触发 `OVERFORCE_YIELD` |
| `μ_warn` | 滑移摩擦比预警线 | `0.45 ~ 0.60` | 取决于纸箱-手掌实测静摩擦系数 `μ_s`，建议设 `0.75 × μ_s` |

### 6.6 与稳态锁存状态机的对接（替代纯开环判据）

在新建的 `scripts/sim2real/` 中迁移 `scripts/sim2sim/policy_runner.py`（L1000–1016）的稳态锁存逻辑时：
- **释放判据 `cond_rel`**：由单看 `contact_val < 0.25` 改为双条件 `AND`：
  `cond_rel = (contact_intent < 0.25) and (not left_hand.in_contact) and (not right_hand.in_contact)`
  确保箱子**真正离开双手**后才切入锁存回站姿，避免箱子挂在手上时提前松劲。
- **抬箱确认 `has_lifted_box`**：结合 `left_hand.in_contact and right_hand.in_contact` 持续 `≥ 0.3 s` 与箱体高度上升共同判定，降低视觉/动捕单帧毛刺造成的误触发。

### 6.7 极简参考实现骨架（`scripts/sim2real/revo2_tactile_ctrl.py`）

```python
class SingleRevo2TactileController:
    """单手 50 Hz 解耦式触觉外环控制器（伪代码骨架，需对接实际 Revo 2 SDK）。"""

    def __init__(self, q_guard, q_wrap, cfg):
        self.q_guard = q_guard            # (6,) 保护性半张微弧手型
        self.q_wrap = q_wrap              # (6,) 最大允许托抱闭合手型（无自碰撞）
        self.cfg = cfg
        self.state = "OPEN_GUARD"
        self.u = 0.0                      # 归一化闭合进度 [0.0=q_guard, 1.0=q_wrap]
        self.f_target = cfg.f_base
        self._cnt_on = self._cnt_off = self._cnt_touch = self._cnt_slip = self._cnt_calm = 0

    @property
    def in_contact(self) -> bool:
        return self.state in ("HOLD_REGULATE", "SLIP_BOOST", "OVERFORCE_YIELD")

    def step(self, contact_intent: float, f_n: float, f_n_max: float,
             f_t: float, f_t_down: float, p_prox: float, tactile_stale: bool):
        # 1. 通信超时降级：冻结加力，仅允许安全张开
        if tactile_stale:
            if contact_intent < 0.25:
                self.state = "RELEASE"
                self.u = max(0.0, self.u - self.cfg.du_release)
            return self._interp_q()

        # 2. 全局过载抢占（护指最高优先级）
        if f_n_max > self.cfg.f_finger_limit or f_n > self.cfg.f_hand_limit:
            self.state = "OVERFORCE_YIELD"
            self.u = max(0.0, self.u - self.cfg.du_yield)
            return self._interp_q()

        # 3. 意图防抖计数
        self._cnt_on = self._cnt_on + 1 if contact_intent >= 0.50 else 0
        self._cnt_off = self._cnt_off + 1 if contact_intent < 0.25 else 0
        slip_idx = f_t / (f_n + 0.5)
        is_slip = (slip_idx > self.cfg.mu_warn) and (f_t_down > self.cfg.f_t_min)

        # 4. 五状态转移与闭合量 u 更新
        if self.state == "OVERFORCE_YIELD":
            if f_n_max < 0.7 * self.cfg.f_finger_limit and f_n < 0.7 * self.cfg.f_hand_limit:
                self.state = "HOLD_REGULATE" if f_n >= self.cfg.f_touch else "OPEN_GUARD"
        elif self.state == "OPEN_GUARD":
            self.u, self.f_target = 0.0, self.cfg.f_base
            if self._cnt_on >= 3:
                self.state = "PRE_CLOSE"
        elif self.state == "PRE_CLOSE":
            if self._cnt_off >= 5:
                self.state = "RELEASE"
            else:
                step_u = self.cfg.du_close * (0.5 if p_prox >= self.cfg.p_near else 1.0)
                self.u = min(1.0, self.u + step_u)
                self._cnt_touch = self._cnt_touch + 1 if f_n >= self.cfg.f_touch else 0
                if self._cnt_touch >= 2:
                    self.state = "HOLD_REGULATE"
        elif self.state in ("HOLD_REGULATE", "SLIP_BOOST"):
            if self._cnt_off >= 5:
                self.state = "RELEASE"
            else:
                if is_slip:
                    self._cnt_slip += 1
                    self._cnt_calm = 0
                    if self._cnt_slip >= 3:
                        self.state = "SLIP_BOOST"
                        self.f_target = min(self.cfg.f_max_safe, self.f_target + self.cfg.df_boost)
                        self._cnt_slip = 0
                else:
                    self._cnt_slip = 0
                    if self.state == "SLIP_BOOST" and slip_idx < 0.8 * self.cfg.mu_warn:
                        self._cnt_calm += 1
                        if self._cnt_calm >= 25:  # 稳定 0.5 s 后回到恒力态
                            self.state = "HOLD_REGULATE"
                            self._cnt_calm = 0
                err = self.f_target - f_n
                if abs(err) > self.cfg.f_deadband:
                    du = max(-self.cfg.du_reg, min(self.cfg.du_reg, self.cfg.k_f * err))
                    self.u = max(0.0, min(1.0, self.u + du))
        elif self.state == "RELEASE":
            self.u = max(0.0, self.u - self.cfg.du_release)
            self.f_target = self.cfg.f_base
            if self.u <= 1e-3 and f_n < self.cfg.f_release:
                self.state = "OPEN_GUARD"

        return self._interp_q()

    def _interp_q(self):
        return (1.0 - self.u) * self.q_guard + self.u * self.q_wrap
```

### 6.8 四步台架标定与联调顺序

1. **Step 1 — 静态标定**：空载测 `10 s` 零偏与噪声峰值（确定 `F_touch / F_release`）；用测力计或标准砝码建立 SDK 原始读数到牛顿（`N`）的换算；手压测试纸箱测出不发生凹陷的最大安全力（设 `F_max_safe`）。
2. **Step 2 — 极限手型验收**：离线测试 `u ∈ [0, 1]` 全行程插值，确认 `q_guard → q_wrap` 过程无拇指/四指自碰撞、无线束拉扯。
3. **Step 3 — 原地静站递箱测试**：机器人原地 `Tracker` 零速站立（带吊绳），先关闭 `SLIP_BOOST` 调稳 `k_f` 与 `F_deadband`（无持续嗡鸣/震荡）；再人为轻向下拉箱子，确认 `SLIP_BOOST` 能及时增压防滑且 `OVERFORCE_YIELD` 手动按压可立刻泄力。
4. **Step 4 — 全流程 `CarryBox` 联调**：先用 `0.4 ~ 0.6 kg` 空纸箱，再逐步加重至 `1.0 ~ 1.2 kg`；全程落盘 `contact_intent / F_n / F_n_max / F_t / slip_idx / state / u`，用于事后复盘阈值与对比实验（`固定手型` vs `外环触觉控制`）。

---

## 7. 上机前安全检查清单（Pre-Flight Checklist）

- [x] **本体型号与自由度**：已通过规格表确认 **`G1edu-U2`（29-DoF，腰 3 + 臂 7×2）**；到货后仍需在 `unitree_sdk2` 中实测底层 `LowCmd` 控制权限与手腕电机型号。
- [ ] **关节映射与转向**：悬空状态下核对 `0..28` 每个关节的 `sdk_to_policy` / `policy_to_sdk` 映射、正方向与零点校准。
- [ ] **物理急停与吊绳**：手持物理急停遥控器处于专人值守状态；保护吊绳承重、扣具与离地余量检查完毕。
- [ ] **末端装配核对**：
  - **方案 A（官方橡胶假手）**：已紧固安装且左右手朝向正确，实称单手在 `145 ~ 195 g` 内，掌心已视需要加贴薄防滑垫，闲置手腕线束已固定防护。
  - **方案 B（Revo 2 灵巧手）**：已独立上电锁定为保护性托抱手型（或已启用第 6 节外环过载泄力），手指无突出硬顶风险。
- [ ] **末端与腕部固件**：检查 `wrist_pitch/yaw`（4010）连接线束无拉扯干涉，设置初期保守力矩/速度限制与温度告警。
- [ ] **通信与算力延迟**：实测以太网 DDS 往返延迟、`Tracker` 单步推理耗时（`< 2 ms`）与 `Generator` 异步周期（`2.5 Hz` 无阻塞主环）。
- [ ] **软件护栏触发测试**：在悬空状态手动模拟非对称倾角超限（`|Roll| > 45°` / 后仰 `Pitch < -35°` / 前倾 `Pitch > 95°`）与位姿丢帧超时，确认能正确切入安全阻尼/锁存，且正常弯腰 `70°~85°` 不会误触发。
- [ ] **测试箱体与场地**：箱体尺寸匹配 **`0.34 × 0.30 × 0.28 m`**（`v6.0` 标称），首测质量 **`0.40 ~ 0.75 kg`**，地面平整防滑、四周留足安全净空。
- [ ] **电量与日志记录**：电池电量充足（避免低压保护突然掉电）；开启高频 `LowState / LowCmd / action / IMU / obj_pose` 落盘记录以便事后复盘。

---

## 8. 宇树官方资源与开发 / 售后导航

### 8.1 开发文档、开源与社区
| 名称 | 链接 |
| :--- | :--- |
| 宇树官网 | https://www.unitree.com/cn |
| 开发资料中心 | https://support.unitree.com/main/zh |
| 开发帮助 | https://serviceconsole.unitree.com/mobile/index.html#/help/DevelopmentGuidelines |
| 官方开源 | https://www.unitree.com/cn/opensource |
| 具身智能社群（Unifolm） | https://www.unifolm.com/ |
| 宇树应用平台（Unistore） | https://unistore.unitree.com/ |
| 开发咨询（提交工单） | https://serviceconsole.unitree.com/index.html#/new-work-order?progress=1&type=develop_help |

### 8.2 使用手册、视频与 APP
| 名称 | 链接 |
| :--- | :--- |
| 产品使用（视频教程） | https://serviceconsole.unitree.com/index.html#/tutorial-videos |
| 产品使用（文档手册） | https://serviceconsole.unitree.com/index.html#/user-manuals |
| APP 下载 | https://serviceconsole.unitree.com/index.html#/app-downloads |

### 8.3 故障排查、序列号与售后维修
| 名称 | 链接 |
| :--- | :--- |
| 设备故障诊断 | https://serviceconsole.unitree.com/mobile/index.html#/help/HowtoUse |
| 问题排障 | https://serviceconsole.unitree.com/mobile/index.html#/help/Troubleshooting |
| 异常排查 | https://serviceconsole.unitree.com/mobile/index.html#/help/0203 |
| 如何查询产品序列号 | https://serviceconsole.unitree.com/mobile/index.html#/help/serialno |
| 售后维修 | https://serviceconsole.unitree.com/mobile/index.html#/help/0201 |
| 在线报修 | https://serviceconsole.unitree.com/index.html#/device-repair |

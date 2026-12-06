# Sim-to-Real 实物硬件配置与迁移参考手册

> **适用工程**：`fusion`（`CarryBox` 全身搬运：`Tracker` 50 Hz RL 底层跟踪 + `Generator` 2.5 Hz 54D 扩散高层规划）  
> **硬件组合**：**Unitree G1 Edu 进阶版（`G1edu-U2`，29-DoF）** + **BrainCo 强脑仿生灵巧手 Revo 2 触觉版（含 RGB 相机）× 2**  
> **文档状态**：🚧 **阶段性参考文档（尚未进行真机实测验证）**。本体型号与末端灵巧手核心规格均已根据采购规格截图录入；部分随箱细项（如实际算力板内存、手腕电机批次、是否附带备用橡胶手、外部位姿源）待实物到货核验。  
> **⚠️ 安全声明**：本文档仅用于 Sim-to-Real 工程对齐与方案规划。未经仿真增重/抗延迟微调、MuJoCo 压测及吊绳保护（Gantry）分步验证，**严禁**将当前仅在仿真橡胶手条件下训练的权重直接上真机运行。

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
| **搬运箱体规格** | `0.31 × 0.31 × 0.34 m`，`0.6 kg`（`box_spec.json`） | 需准备同尺寸轻质纸箱 / 泡沫箱 | DR 覆盖 `0.5×~2.0×`（**`0.3 ~ 1.2 kg`**） | 🟢 **低** |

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
| 🟡 **适配** | **稳态锁存高度判据** | 参考 `scripts/sim2sim/policy_runner.py`（L1003–1015） | `pel_z > 0.52` 与 `max_ankle_z <= 0.085` 依赖仿真世界系高度；真机若无全局动捕测机身/脚踝高度，需改为基于支撑脚 FK 的相对高度或静止判据 | — |

### 4.3 进阶可选修改（Phase 3，基础搬运跑通后）
- 接入 Revo 2 **触觉数据**（压力/摩擦力/方向/接近觉），替换开环 `contact_label` 判断并实现低频闭环防滑抓握；
- 接入 **双腕 1080p 广角 RGB 相机**（结合头部 D435i / Mid-360）实现近场箱体 6DoF 位姿估计，摆脱外部动捕依赖。

---

## 5. 分阶段 Sim-to-Real 迁移路线图

遵循 **“先安全、后精度、再灵巧”** 原则，分 4 个阶段推进：

### Phase 0：仿真侧硬件对齐与抗延迟补齐（上机前必做）
1. **末端质量与惯量对齐**：
   - **快速方案**：在 `Tracker` 域随机化中为 `left/right_rubber_hand` 单独设置质量随机化至 **`0.35 ~ 0.50 kg`**（覆盖 `0.383 kg` 裸手及法兰/线束），同步前移质心 `2~3 cm` 并开启 `recompute_inertia=True`，基于 `tracker_stand_ft.pt` 短程微调。
   - **标准方案**：获取宇树/强脑官方 **G1 + Revo 2 URDF**（锁定 6 DoF 手指为固定托抱姿态），替换碰撞体与精确惯量张量，更新 `_palm_local_offset_from_wrist` 后微调 `Tracker`（若已用服务器训练，训练命令须按项目规范经 `trainreg run -- ...` 启动）。
2. **动作 / 通信延迟随机化**：
   - 在 `Tracker` 训练与 MuJoCo Sim2Sim 验证中加入 **`1 ~ 2` 步（`20 ~ 40 ms`）动作延迟缓冲**，并对 IMU 角速度、关节角/角速度、箱体 6DoF 位姿注入实机量级噪声（如位置 `±1~2 cm`、姿态 `±2~3°`）。
3. **MuJoCo 压测验收**：
   - 在 `0.383 ~ 0.45 kg` 末端质量 + `40 ms` 延迟 + 传感器噪声下，确认静站不踮脚、不漂移，连续搬运成功率与终态误差达标后再进入实机环节。

### Phase 1：双线程异步部署架构与安全护栏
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
- **姿态保护**：机身 Roll 或 Pitch 超过 **`40°`** 时，立即切断策略输出并切换至安全阻尼模式（`kp = 0`, 适度 `kd`）。
- **关节软限位与力矩限幅**：所有关节指令裁剪在 `0.9 × joint_limit` 内；腕部 `wrist_pitch/yaw` 建议初期额外收紧力矩与角速度软上限，防止高速甩手损坏 Revo 2。
- **看门狗（Watchdog）**：`LowState` 超时（如 `> 40 ms`）或动捕位姿丢帧超时（如 `> 200 ms`）时，高层禁止继续推进目标并触发平稳减速/锁存。
- **平滑过渡**：上电切入策略前，用 `2 ~ 3 s` 线性/余弦插值把关节从当前角平滑拉至 `default_joint_pos`，严禁阶跃跳变。

### Phase 2：吊绳保护（Gantry）分步上机
1. **Step 2.1 悬空验证**：机器人在吊架上双脚离地，先以极低增益测试 29 个关节索引、转向与 `default_joint_pos` 姿态完全正确。
2. **Step 2.2 静态零速站立**：轻放落地（保持吊绳松弛可随时兜底），仅运行 `Tracker` 零速站立，核实无踮脚、无踝关节自激振荡、腕部无明显下垂。
3. **Step 2.3 空手慢走**：给小幅平滑参考指令验证步态切换与停稳锁存。
4. **Step 2.4 护指搬运测试（强烈建议！）**：
   - **优先方案**：若随箱配有原厂橡胶手，**先拆下 Revo 2、换装原厂橡胶手**跑通 `0.31 × 0.31 × 0.34 m / 0.6 kg` 轻质瓦楞纸箱/泡沫箱全流程搬运。
   - **带 Revo 2 方案**：必须先将 Revo 2 独立锁定为**半张微弧/五指并拢的保护性固定托抱手型**（避免指尖前伸硬顶箱体），可在箱体接触面加贴薄 EVA 防滑泡棉缓冲，并随时监控 4010 腕部电机电流与温度。
   - 初期位姿源强烈建议使用**外部动捕（OptiTrack / Vicon）**，将“控制 Sim2Real”与“感知 Sim2Real”解耦排查。

### Phase 3：发挥 Revo 2 触觉与双腕相机优势（进阶演进）
在基础托抱稳定后，可逐步解锁 Revo 2 的高价值硬件能力：
- **触觉闭环防滑**：读取 Revo 2 的**压力、摩擦力、方向、接近觉**信号，作为真实 `contact_label` 检测依据，替代纯几何距离判断；当切向摩擦力/滑移趋势增大时，低频微调手指包络力（利用 `50 N` 握力 / `15 N` 捏力与 `0.1°` 精度）提升重箱与光滑箱体稳定性。
- **双腕视觉近距感知**：利用双手腕自带的 **1920×1080、`130°` 广角 RGB 相机**（覆盖抱箱时头部相机极易被双臂/胸口遮挡的近场盲区），做箱体 AprilTag / 6DoF 位姿融合估计或近距离视觉伺服，逐步摆脱对外部动捕的依赖。

---

## 6. 上机前安全检查清单（Pre-Flight Checklist）

- [x] **本体型号与自由度**：已通过规格表确认 **`G1edu-U2`（29-DoF，腰 3 + 臂 7×2）**；到货后仍需在 `unitree_sdk2` 中实测底层 `LowCmd` 控制权限与手腕电机型号。
- [ ] **关节映射与转向**：悬空状态下核对 `0..28` 每个关节的 `sdk_to_policy` / `policy_to_sdk` 映射、正方向与零点校准。
- [ ] **物理急停与吊绳**：手持物理急停遥控器处于专人值守状态；保护吊绳承重、扣具与离地余量检查完毕。
- [ ] **灵巧手保护**：确认已换装原厂橡胶手，**或** Revo 2 已独立上电锁定为保护性托抱手型且手指无突出硬顶风险。
- [ ] **末端与腕部固件**：检查 `wrist_pitch/yaw`（4010）连接线束无拉扯干涉，设置初期保守力矩/速度限制与温度告警。
- [ ] **通信与算力延迟**：实测以太网 DDS 往返延迟、`Tracker` 单步推理耗时（`< 2 ms`）与 `Generator` 异步周期（`2.5 Hz` 无阻塞主环）。
- [ ] **软件护栏触发测试**：在悬空状态手动模拟倾角超限（`> 40°`）与位姿丢帧超时，确认能正确切入安全阻尼/锁存。
- [ ] **测试箱体与场地**：箱体尺寸匹配 **`0.31 × 0.31 × 0.34 m`**，首测质量 **`0.4 ~ 0.6 kg`**（轻质空纸箱/泡沫箱），地面平整防滑、四周留足安全净空。
- [ ] **电量与日志记录**：电池电量充足（避免低压保护突然掉电）；开启高频 `LowState / LowCmd / action / IMU / obj_pose` 落盘记录以便事后复盘。

---

## 7. 宇树官方资源与开发 / 售后导航

### 7.1 开发文档、开源与社区
| 名称 | 链接 |
| :--- | :--- |
| 宇树官网 | https://www.unitree.com/cn |
| 开发资料中心 | https://support.unitree.com/main/zh |
| 开发帮助 | https://serviceconsole.unitree.com/mobile/index.html#/help/DevelopmentGuidelines |
| 官方开源 | https://www.unitree.com/cn/opensource |
| 具身智能社群（Unifolm） | https://www.unifolm.com/ |
| 宇树应用平台（Unistore） | https://unistore.unitree.com/ |
| 开发咨询（提交工单） | https://serviceconsole.unitree.com/index.html#/new-work-order?progress=1&type=develop_help |

### 7.2 使用手册、视频与 APP
| 名称 | 链接 |
| :--- | :--- |
| 产品使用（视频教程） | https://serviceconsole.unitree.com/index.html#/tutorial-videos |
| 产品使用（文档手册） | https://serviceconsole.unitree.com/index.html#/user-manuals |
| APP 下载 | https://serviceconsole.unitree.com/index.html#/app-downloads |

### 7.3 故障排查、序列号与售后维修
| 名称 | 链接 |
| :--- | :--- |
| 设备故障诊断 | https://serviceconsole.unitree.com/mobile/index.html#/help/HowtoUse |
| 问题排障 | https://serviceconsole.unitree.com/mobile/index.html#/help/Troubleshooting |
| 异常排查 | https://serviceconsole.unitree.com/mobile/index.html#/help/0203 |
| 如何查询产品序列号 | https://serviceconsole.unitree.com/mobile/index.html#/help/serialno |
| 售后维修 | https://serviceconsole.unitree.com/mobile/index.html#/help/0201 |
| 在线报修 | https://serviceconsole.unitree.com/index.html#/device-repair |

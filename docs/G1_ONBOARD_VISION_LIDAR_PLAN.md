# Unitree G1 (`G1_edu_u2`) 全机载无码视觉（D435i）+ 激光雷达（Mid-360）接入工程方案（v2.0 审阅修订版）

> **适用策略版本**：已冻结的 `v6.0-carrybox-sim2real`（[RELEASE_v6.0_carrybox_sim2real.md](file:///d:/robot/rework/fusion/docs/RELEASE_v6.0_carrybox_sim2real.md)）  
> **硬件目标**：Unitree G1 Edu 进阶版（`G1_edu_u2`，29-DoF + 官方橡胶假手 `170 g/只`）+ **全机载 PC2（Jetson Orin NX 16 GB，总 15 GiB / 可用 13 GiB，1.9 TB NVMe 剩 1.8 TB）**  
> **已核验板端系统**：`Ubuntu 20.04.6 LTS (Focal)` · `L4T R35.3.1 (JetPack 5.1.1)` · `CUDA 11.4` · `TensorRT 8.5.2` · `Python 3.8.10` · 预装 **`ROS 2 Foxy` / `ROS 1 Noetic`**  
> **传感器配置**：原生头部 **Intel RealSense D435i**（深度原生 FOV **`87°×58°`**，最小有效深度 `~0.28 m`）+ 原生头部 **Livox Mid-360**（规格最小测距 `0.1 m`，默认 IP `192.168.123.120`，⚠️ 物理倒装 `Roll = 180°` 待上板实测核验）+ `pelvis` 主 IMU（500 Hz）与 29-DoF 关节编码器  
> **核心原则**：**无定位码（Zero-Tag）自然纸箱** · **零外部动捕** · **纯机载独立运行** · **KISS 优先（首测纯深度几何，不引入 YOLO 与非必要 ROS 耦合）** · **零策略重训（复用 v6.0 权重）**  
> **文档状态**：✅ 工程设计方案 **v2.1（已完成代码落地与本地 500 Hz MuJoCo Stage 0 虚拟 D435i 深度点云闭环 6/6 全通过）**；板端 Orin NX 耗时与内存仍为**目标预算估计值**，待 Phase 3 上板实测回填。

---

## 一、 第一性原理分析：彻底解耦“箱体局部感知”与“世界目标定位”

已冻结的 `v6.0-carrybox-sim2real` 策略包含 **50 Hz `Tracker`（510-D）** 与 **固定 2.5 Hz（`interval=20`）`Generator`（54-D）**，本体观测（`base_ang_vel`、`project_gravity`、`q`、`qd`、`last_action`）全部直接来自 `unitree_sdk2` 的 `LowState`（500 Hz）。脱离外部动捕后，策略对外部世界的感知仅需 **2 个相对 `torso_link`（`hoi_task.py` `anchor_idx=7`）的位姿量**：

1. **箱体相对躯干位姿**（`obj_pos_b ∈ ℝ³`，`obj_ori_b`）：50 Hz `Tracker`（转 `rot6d`）与 2.5 Hz `Generator`（输入 `wxyz` 四元数，内部转 `rot6d`）都需要；
2. **目标点相对躯干位姿**（`target_obj_pos_b ∈ ℝ³`，`target_obj_ori_b`）：**仅 2.5 Hz `Generator` 需要**。

### 关键架构纠偏（对比 v1.0）
- **绝不让 `obj_pos_b` 绕道 10 Hz LIO 世界系**：D435i 刚性固联在 `torso_link` 上，相机测出的箱体位姿天然就是 `torso_link` 下的局部量（总延迟约 33 ms + 几何计算，落入训练期 `40~60 ms` 建模窗口）。若先转世界系再靠 10 Hz LIO 反投影回 `torso_link`，会引入 `>100 ms` 等效延迟（走/弯腰时引入 4~5 cm 误差），超出训练分布。
- **重力与地面高度不依赖 LIO**：`torso_link` 相对重力竖直系的姿态直接由 **`500 Hz pelvis IMU × R_waist(q12, q13, q14)`** 零延迟算得，地面相对 `torso_link` 的高度直接由 **500 Hz 支撑腿 FK** 算得。
- **验证状态诚实声明**：`v6.0` 在 `Tracker` 训练期已建模 `40/60 ms` 相机延迟、`25 Hz` ZOH、`±2.5 cm / ±3°` 外参偏置及 `< 0.36 m` 掌心 FK 替代（`trainer.py` L1565–1574），但 `run_sim2sim.py` 此前未暴露 `--cam_delay_steps / --cam_zoh_period` CLI 且 `policy_runner.py` 未实现盲区 FK 切换；`Generator` 训练期（`generator_dataset.py`）亦**未注入**相机位姿噪声。因此 **Stage 0 闭环验证是上机前的强制前置门禁，而非可选项**。

### 传感器严格分工表（KISS 最简职责）

| 传感器 / 模块 | 频率 | 唯一核心职责 | 物理边界与处理原则 |
| :--- | :---: | :--- | :--- |
| **Intel RealSense D435i**（原始深度图 `640×480`） | 30 Hz | **箱体局部 3DoF/6DoF 主测量**：在重力对齐躯干系下直接输出 `obj_pos_b / obj_ori_b`（纯深度几何顶面矩形拟合，**不依赖 RGB 与 LIO**） | 最小有效深度 `~0.28 m`；原生深度垂直 FOV **`58°`**（远优于对齐 RGB 的 `42°`，地面近距可视延伸至 `~0.29 m`）；近胸 `< 0.36 m` 被双臂遮挡时交由掌心 FK |
| **双腕编码器正运动学**（`estimate_box_pose_b_from_palms`） | 50 Hz | **近胸盲区 0 延迟接管**：当 `contact_intent > 0.5` 且 `|obj_pos_b| < 0.36 m` 时直接由双掌中心与手腕朝向推算 `(obj_pos_b, obj_ori_b)` | 与 `hoi_task.py` L292 / L889–905 完全同源；松手瞬间立刻冻结地面投影快照，**禁止**脱手后继续沿用掌心 FK |
| **Livox Mid-360 + `FAST-LIO2`** | 10 Hz | **仅负责世界系目标点投影**（`T_W←torso → target_obj_pos_b / target_obj_ori_b` 给 2.5 Hz Generator），外加松手/短时遮挡兜底缓存 | 规格最小测距 `0.1 m`；物理倒装时地面盲区半径约 `0.95 m`（箱顶约 `0.73 m`），**首测取消 `LIDAR_SEARCH`**，不用于近距找箱 |
| **`pelvis` IMU + 29-DoF 编码器**（`LowState`） | 500 Hz | ① 本体观测；② `R_pelvis · R_waist` 实时提供 `torso` 重力方向；③ 支撑腿 FK 实时提供地面高度与稳态锁存所需的 `pel_z / max_ankle_z` | 与 `unitree_sdk2` 直连，**控制主进程不接入 ROS** |

---

## 二、 全机载系统架构与共用 `PolicyRuntime` 核心层

### 2.1 中间件隔离原则与进程拓扑
1. **50 Hz 实时控制主进程完全不接入 ROS**：仅使用 `unitree_sdk2(_python)`、ONNXRuntime（CPU FP32 跑 Tracker）和本地 IPC（UDP / 共享内存），彻底杜绝 ROS 回调/DDS 抖动波及底层力控。
2. **避免跨进程 GPU 抢占**：CUDA Stream 优先级在 Jetson 上**无法跨进程生效**。本方案将 **50 Hz `Tracker` 放在 CPU（ONNXRuntime FP32，绑定独立 CPU 核）**，GPU 仅留给 **2.5 Hz `Generator`（TensorRT 8.5 FP16）**，彻底消除多上下文 GPU 时间片竞争（上板先实测 `Tracker` CPU 延迟，仅当实测 `> 4 ms` 时再考虑与 Generator 合并至同进程 GPU）。
3. **ROS 节点隔离**：`FAST-LIO2` 运行在独立进程（**ROS 1 Noetic** 或 **ROS 2 Foxy** 均可；若选 **ROS 2 Foxy**，必须设置独立 `ROS_DOMAIN_ID` 或 `ROS_LOCALHOST_ONLY=1`，避免与宇树内部 `unitree_sdk2` 使用的 DDS Domain 0 冲突），仅通过本地回环 UDP/共享内存向外广播带时间戳的 $T_{W \leftarrow \text{torso}}$。

```mermaid
flowchart TB
    subgraph HW["G1_edu_u2 原生硬件"]
        SDK["unitree_sdk2 LowState (500Hz)<br/>pelvis IMU + 29-DoF q, qd"]
        D435["RealSense D435i (30Hz)<br/>640x480 原生深度流 (87°x58°)"]
        MID["Livox Mid-360 (10Hz 点云 + 200Hz IMU)<br/>eth0: 192.168.123.120"]
    end

    subgraph IPC_PERC["独立感知进程 (不阻塞控制主环)"]
        LIO["进程 A: FAST-LIO2 (C++, ROS1 Noetic / ROS2 Foxy 隔离域)<br/>本体/箱体裁剪 + 重力对齐 → UDP 发送 10Hz T_W_torso"]
        GEO["进程 B: 纯深度几何箱体检测 (30Hz, CPU)<br/>读取最新 pelvis IMU+腰/腿 FK → 顶面矩形拟合 (L-Shape 兜底)<br/>直接输出 torso_link 系 obj_pose_b + 置信度"]
    end

    subgraph CTRL_PROC["实时控制主进程 (无 ROS, 纯 unitree_sdk2)"]
        FUSE["三源融合与盲区状态机 (50Hz)<br/>VISION_TRACK ↔ BLIND_FK_LOCK ↔ RELEASE_HOLD<br/>(供 Generator 侧加轻量低通滤波)"]
        RT["共用 PolicyRuntime 运行时逻辑层 (sim2sim / sim2real 同源)<br/>• cmd_lag_steps=5 FIFO  • 异步相位对齐 + crossfade_steps=4<br/>• start_blend=10 / walk_guide  • C4(箱+目标同乘)<br/>• 稳态锁存(腿FK高度)  • 死锁逃逸(60步)"]
        GEN["异步规划线程: Generator 54-D (固定 2.5Hz / 每20步)<br/>TRT 8.5 FP16 骨干 + NumPy DDIM(16步)/Normalizer/EMA/10→50Hz插值"]
        TRK["硬实时控制主环: Tracker 510-D (50Hz, CPU ONNXRuntime FP32)<br/>从 ckpt 读取 kp/kd/default/scale + SDK↔Policy 置换"]
        SAFE["SafetyGuard 安全护栏<br/>MotionSwitcher 确认 / 软限位 0.9x / 非对称倾角(前倾95°) / 看门狗 / 阻尼切出"]
    end

    MID --> LIO
    D435 --> GEO
    SDK -->|"500Hz IMU + 腰/腿 q"| GEO
    SDK -->|"500Hz q, qd, IMU"| FUSE
    SDK -->|"500Hz LowState"| TRK
    LIO -->|"10Hz T_W_torso (UDP)"| FUSE
    GEO -->|"30Hz 局部 obj_pose_b (SHM/UDP)"| FUSE

    FUSE -->|"原子双缓冲: obj_b, target_b"| RT
    RT <-->|"异步触发 & 延迟补偿切入"| GEN
    RT -->|"ref_cmd_36 + obj_b(9D)"| TRK
    TRK --> SAFE
    SAFE -->|"50Hz LowCmd (SDK 序)"| SDK
```

### 2.2 必须抽离并复用的 `PolicyRuntime` 运行时逻辑层（源码逐项对齐）

先前 `S1–S6` 在 MuJoCo 通过的关键不仅在于 `Tracker` 与 `Generator` 两个权重，更在于 [policy_runner.py](file:///d:/robot/rework/fusion/scripts/sim2sim/policy_runner.py) 中验证过的胶水逻辑。写代码前第一步，将与 MuJoCo 解耦的纯逻辑抽离为 **`PolicyRuntime`** 类（输入统一观测字典，输出 29-DoF `q_target`），**`sim2sim` 与机载 `sim2real` 共享同一份实现**：

| 运行时模块 | 源码验证参数与细节 | 对应源码位置 | 机载 / 异步适配要求 |
| :--- | :--- | :--- | :--- |
| **`last_command` 延迟 FIFO** | `cmd_lag_steps=5`（Generator 看到的始终是 5 步前已执行的 36-D 命令） | `policy_runner.py` L1165 | 原样复用，按 50 Hz 控制步推进 |
| **重规划周期** | **严格固定 `20` 步（`2.5 Hz`）** | `run_sim2sim.py` L64 | 禁止随意改到 5 Hz（偏离验证分布） |
| **起步 / 解锁混合** | `init_cmd_mode="auto"`（自动选择 `walk_guide` / `zero_stand`），`start_blend_steps=10` | `policy_runner.py` L895–907 | 首次起动用平滑过渡；进入自主搬运时复用 |
| **块边界交叉淡化** | `crossfade_steps=4`，**只淡化连续维 `[:35]`，绝不淡化 `contact` 位 `[35]`** | `policy_runner.py` L988–995 | 见下方 **异步相位对齐公式** |
| **C4 航向规范化** | 若启用静态 C4 偏置，**`target_quat_w` 必须与箱体四元数同乘同一个 `c4_box_quat_mul`** | `policy_runner.py` L944–948 | 严禁只规范化箱体而漏掉目标点 |
| **放箱稳态锁存** | `effective_lift (> rest_obj_z + 0.15)`、`obj_z < rest_obj_z + 0.04`、`obj_speed < 0.06`、`goal_dist_xy < 0.55`、`contact < 0.25`、`pel_z >= 0.58`、`proj_grav_z <= -0.90`、`max_ankle_z <= 0.085` 持续 `10` 帧；切入后 `12` 步速度归零 + `40` 步余弦平滑回对称 `default_joint_pos` | `policy_runner.py` L1204–1254 | 真机无动捕高度：`pel_z` 与 `max_ankle_z` 改由**支撑腿 FK**实时计算（相对最低脚底面高度） |
| **预抓死锁逃逸** | `not has_lifted_box` 且 `goal_dist_xy > 0.20` 时若低速静止达 `60` 步（3 块），换 RNG seed 重新采样 | `policy_runner.py` L1256–1281 | 原样保留，同时记录告警日志 |

#### 异步 Generator 推理延迟相位对齐（核心新增）
`sim2sim` 中 Generator 是同步推理（第 $k$ 步取观测，第 $k$ 步即执行新规划的第 `0` 帧）。机载改为异步线程后，设在第 $k_0$ 步快照观测并派发推理，推理耗时 $T_{\text{gen}}$（预计 `45~80 ms`，对应 $\Delta k = \text{round}(T_{\text{gen}} / 0.02) \in [2, 4]$ 个控制步），于第 $k_1 = k_0 + \Delta k$ 步产出长度为 `36` 帧（`n_action_steps=8`, `downsample=5`）的新块 `pred_bfs`：
1. 在 $k \in [k_0, k_1 - 1]$ 期间，主环**无缝继续消费上一规划块的剩余尾帧**（因为一块长 `36` 帧、重规划间隔 `20` 帧，有 `16` 帧即 `320 ms` 富余缓冲！）；
2. 在 $k_1$ 时刻收到新块后，**严禁从第 `0` 帧开始执行**（会回退 `40~80 ms` 相位）；必须**丢弃已流逝的前 $\Delta k$ 帧**，从 `cmd_idx = Δk` 处切入执行；
3. 将 `crossfade_steps=4` 的交叉淡化对齐到 `[cmd_idx, cmd_idx + 4)` 与旧块继续步进的对应 `4` 帧之间（仅淡化 `[:35]`，保留 `[35]` contact 位），彻底消除异步块切换时的姿态回弹跳变！

---

## 三、 精确坐标系链：完全闭环定义（含重力对齐、D435i 内外参与 Mid-360 倒装）

### 3.1 URDF 标称固定外参（核实自 `g1_29dof_rev_1_0_with_rubber_hand.urdf` L547–576）

| 坐标系名称 | 父连杆 | 平移 $\mathbf{t}\ [\text{m}]$ | 欧拉角 $\text{rpy}\ [\text{rad}]$ | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| `d435_link` | `torso_link` | `(0.05762, 0.01753, 0.42987)` | `(0, +0.83078, 0)` | 头部前下方约 `47.6°` 俯拍 |
| `mid360_link` | `torso_link` | `(0.00028, 0.00003, 0.41618)` | `(0, +0.04014, 0)` | ⚠️ URDF **不含** `roll = π` 倒装旋转 |
| `imu_in_pelvis` | `pelvis` | `(0.04525, 0.00000, -0.08339)` | `(0, 0, 0)` | `LowState.imu_state` 主 IMU |

### 3.2 D435i 局部链：深度光学系 → `torso_link` → 重力对齐躯干系（零 LIO 依赖）

1. **深度光学系外参（修正 ~15 mm 镜头偏置）**：
   - D435i 机身基准 `d435_link` 与深度左目（`depth_optical_frame`）/彩色镜头（`color_optical_frame`）之间存在约 `15 mm` 量级横向镜头偏移。
   - **要求**：读取 `librealsense` 出厂 `rs2` 内外参（若纯深度模式则取深度左目到机身中心外参；若启用对齐 RGB 则再叠加 `depth_to_color` 工厂外参），经标准光学系旋转矩阵转换到 `d435_link`：
     $$
     R_{\text{d435\_link} \leftarrow \text{cam\_opt}} =
     \begin{bmatrix}
     0 & 0 & 1 \\
     -1 & 0 & 0 \\
     0 & -1 & 0
     \end{bmatrix}
     $$
     再叠加上手眼微调残差 $\Delta T_{\text{d435\_calib}}$ 得到 $T_{\text{torso} \leftarrow \text{depth\_opt}}$。
2. **500 Hz 实时重力对齐与地面高度（不经过 LIO）**：
   - 由 `LowState.imu_state` 得骨盆相对重力竖直系的倾角姿态 $R_{g \leftarrow \text{pelvis}}$（仅取 roll/pitch，yaw 设为 0），乘以 3 轴腰部编码器正运动学 $R_{\text{pelvis} \leftarrow \text{torso}}(q_{12}, q_{13}, q_{14})$，实时得到躯干在重力对齐系（`+Z` 严格竖直向上、`+X` 沿躯干前向水平投影）下的旋转矩阵：
     $$R_{g \leftarrow \text{torso}} = R_{g \leftarrow \text{pelvis}} \cdot R_{\text{pelvis} \leftarrow \text{torso}}(q_{12}, q_{13}, q_{14})$$
   - 由双腿 12-DoF 编码器 FK 算得左右脚底面在重力对齐躯干系中的最低点高度 $z_{\text{floor,g}}$（即地平面方程 $z_g = z_{\text{floor,g}}$）。
   - **零工具自检**：用深度图空地面 RANSAC 拟合出的平面法向与距相机高度，直接对比由 `pelvis IMU + 腿/腰 FK` 预测的地面平面；若倾角差 `> 1°` 或高度差 `> 1.5 cm`，立刻暴露 `d435_link` 安装角偏差并直接标定出 $\Delta T_{\text{d435\_calib}}$！

### 3.3 Mid-360 与 `FAST-LIO2` 完整世界坐标链（补齐全部 6 项缺口）

1. **倒装先实测、再定公式**：
   - 上板后**先采集 1 帧原始 Mid-360 点云核验**：若在默认 `livox_ros_driver2` 原始输出中地面点出现在 **$z \approx +1.2\text{ m}$**（正 Z 朝下），即实证物理倒装 `Roll = π`。
   - 明确定义原始传感器系到 `torso_link` 的固定外参（显式包含倒装 $R_x(\pi)$，因 URDF 的 `mid360_link` 未含此翻转）：
     $$T_{\text{torso} \leftarrow \text{mid\_raw}} = T_{\text{torso} \leftarrow \text{mid360\_link}} \cdot \begin{bmatrix} R_x(\pi) & \mathbf{0} \\ \mathbf{0}^\top & 1 \end{bmatrix}$$
2. **FAST-LIO2 内部配置铁律**：
   - 保持原始倒装点云与原始内置 IMU 同系送入 `FAST-LIO2`（严禁只翻点云不翻 IMU）；
   - 配置 Mid-360 官方雷达到内置 IMU 偏移：`extrinsic_T: [-0.011, -0.02329, 0.04412]`，`extrinsic_R: I_3`，且强制 **`extrinsic_est_en: false`**；
   - **本体与怀中箱体裁剪**：设置球形近场盲区 `blind >= 0.5 m`，并在点云回调前端基于双臂/躯干 FK（或前下方动态包围盒）裁剪掉进入雷达视野的机器人双臂与怀抱箱体点，防止随身运动物体拖偏里程计。
3. **重力对齐与地面原点标定（消除初始前倾与 1.2 m 高度偏置）**：
   - `FAST-LIO2` 内部世界系 $W_{\text{lio}}$ 等于开机首帧 IMU 坐标系（姿态为单位阵、原点位于雷达中心约离地 `1.22 m`），**不与重力对齐**！
   - 开机静站 2 秒初始化阶段，读取 `FAST-LIO2` 估计的重力向量 $\mathbf{g}_{\text{lio}}$（或同步 `pelvis IMU + 腰 FK` 映射结果），求解最小旋转矩阵 $R_{\text{align}}$ 使 $R_{\text{align}} (-\hat{\mathbf{g}}_{\text{lio}}) = [0, 0, 1]^\top$，并令初始躯干水平前向对齐 $+X_W$；
   - 用开机瞬间支撑腿 FK（或地面点云 RANSAC）求得雷达初始离地高度 $h_0 \approx 1.22\text{ m}$，建立严格水平、地面 $z_W = 0$ 的正向世界系 $W$：
     $$T_{W \leftarrow W_{\text{lio}}} = \begin{bmatrix} R_{\text{align}} & [0, 0, h_0]^\top \\ \mathbf{0}^\top & 1 \end{bmatrix}$$
4. **目标点实时投影（按 10 Hz 输出时间戳对齐给 2.5 Hz Generator）**：
   $$T_{W \leftarrow \text{torso}}(t) = T_{W \leftarrow W_{\text{lio}}} \cdot T_{W_{\text{lio}} \leftarrow \text{mid\_raw}}(t) \cdot \left(T_{\text{torso} \leftarrow \text{mid\_raw}}\right)^{-1}$$
   $$T_{\text{torso} \leftarrow \text{target}}(t) = \left(T_{W \leftarrow \text{torso}}(t)\right)^{-1} \cdot T_{W \leftarrow \text{target}}$$
   *(注：`FAST-LIO2` 默认按雷达帧率输出 `10 Hz` 里程计；因目标点仅喂给 `2.5 Hz` Generator，直接按最近时间戳读取/线性外推即可，**不再额外自研 200 Hz IMU 外推器**，严守 KISS 原则。)*

---

## 四、 无码箱体检测：首测纯深度几何顶面矩形拟合（KISS 最优）

针对首测干净平地单箱场景（箱体固定为 `v6.0` 训练规格 **$L_x = 0.34\text{ m},\ L_y = 0.30\text{ m},\ L_z = 0.28\text{ m}$**，质量 **`0.40 ~ 0.75 kg`**）：

### 4.1 为什么首测放弃 YOLO，直接用纯深度几何？
1. **视场红利**：D435i 原生深度图 FOV 为 **`87°×58°`**，而对齐 RGB 后的有效重叠 FOV 仅 **`69°×42°`**。站立（高 `1.23 m`，俯拍 `47.6°`）时，对齐 RGB 下沿只能看到地面 `~0.54 m` 以外，`0.55 m` 起步处箱顶前部会被截掉约 `5 cm`；改用原生深度图后，下沿倾角达 `76.6°`，地面可视延伸至 **`~0.29 m`**，箱体全程完整可见！
2. **顶面完整可见**：在 `47.6°` 俯拍视角下，箱体顶面（`0.34 × 0.30 m` 完整矩形）在绝大多数接近距离上无遮挡完整可见，直接拟合顶面最小外接矩形即可同时拿到中心与航向，比侧面 L-Shape 更直接稳健！
3. **零训练零显存**：完全省去 Stage 2 采集/标注/微调 `YOLO11n-seg` 的流程与 GPU 占用。仅当后续推广到复杂杂乱多物环境时，再把 `YOLO11n-seg (TRT FP16)` 作为前置 ROI 掩码插件接回。

### 4.2 纯深度几何流水线（4 步，全部在重力对齐躯干系完成）
1. **Step 1 — 深度反投影与工作区裁剪（30 Hz, CPU）**：
   - 取 `640×480` 原始深度图（降采样 `2×2` 或体素 `1.5 cm`），经 $T_{\text{torso} \leftarrow \text{depth\_opt}}$ 与 $R_{g \leftarrow \text{torso}}$ 变换到重力对齐躯干系，并减去腿部 FK 地面高度 $z_{\text{floor,g}}$，得到每点离地高度 $z_{\text{above}}$；
   - 剔除自身躯干/双臂包络（基于当前关节角 FK 的简单圆柱/球包络裁剪），并裁剪前方工作区（$x_g \in [0.20, 2.00]\text{ m},\ |y_g| < 1.00\text{ m}$）。
2. **Step 2 — 顶面切片提取与欧式聚类（主路径）**：
   - 取箱顶高度窗 **$z_{\text{above}} \in [0.24, 0.32]\text{ m}$** 的点云，做欧式聚类（邻域半径 `4 cm`）；
   - 按已知顶面几何先验过滤簇：长宽落在 `[0.25..0.40] × [0.22..0.36] m`、点数 `> 80`（若存在多簇，取最靠近上一帧追踪位置的簇）。
3. **Step 3 — 2D 最小外接矩形直出 `(x_c, y_c, yaw)`（L-Shape 侧面拟合兜底）**：
   - **主路径（顶面完整）**：对顶面点云求 2D 最小面积外接矩形（或固定尺寸 `0.34×0.30` 矩形 ICP 拟合），直接输出矩形几何中心 $(x_c, y_c)$ 与主轴偏航角 $\theta$（长边对齐 $L_x=0.34\text{ m}$，短边对齐 $L_y=0.30\text{ m}$），中心高度锁定 $z_c = 0.14\text{ m}$、$\text{roll} = \text{pitch} = 0$，再由 $R_{g \leftarrow \text{torso}}^\top$ 转回 `torso_link` 系；
   - **兜底路径（弯腰低头视角仅见侧面）**：若顶面有效点数 `< 40`，回落取箱身高度窗 $z_{\text{above}} \in [0.04, 0.25]\text{ m}$ 点云做已知尺寸 `0.34×0.30` L-Shape 侧面/单面法向内推半厚度拟合。
4. **Step 4 — C4 航向连续化与双路滤波**：
   - **C4 连续化**：在 $\{\theta_t + k\frac{\pi}{2}\}_{k=0..3}$ 中取最接近上一帧锁定航向 $\hat{\theta}_{t-1}$ 的等效角（首帧自动对齐长边 `0.34 m` 沿前进方向，与 `v6.0` 训练一致）；
   - **分流滤波（解决 Generator 无相机噪声训练问题）**：
     - 喂给 **50 Hz Tracker** 的 `obj_pos_b / obj_ori_b`：仅做轻度异常值门限（防单帧飞点），保留最小延迟；
     - 喂给 **2.5 Hz Generator** 的 `obj_pos_b / obj_ori_b`：叠加一层低通 EMA 滤波（如 $\alpha \in [0.3, 0.5]$，在 Stage 0 调定），防止未经相机噪声训练的 Generator 因 1~2 cm 视觉抖动在重规划边界发生模式跳变。

---

## 五、 盲区位姿状态机与安全中止机制（消除死区与开环摔倒风险）

首测删去 `LIDAR_SEARCH`，收紧聚焦在 3 个边界清晰、无死区的位姿状态 + 1 个 **Tracker 在环** 的安全恢复模式（运行于 50 Hz）：

```mermaid
stateDiagram-v2
    [*] --> VISION_TRACK : 开机/箱体置于前方安全工作区 (0.5~1.2m)
    VISION_TRACK --> BLIND_FK_LOCK : contact_intent > 0.5 且 |obj_pos_b| < 0.36m<br/>(与 trainer.py L1569-1573 对齐)
    BLIND_FK_LOCK --> RELEASE_HOLD : contact_intent < 0.25 (松手瞬间立刻退出 FK!)
    RELEASE_HOLD --> VISION_TRACK : D435i 重新稳定锁定箱体 ≥ 3~5 帧
    VISION_TRACK --> TRACKER_SAFE_STAND : 操作员触发中止 / 视觉连续丢帧 > 0.4s
    BLIND_FK_LOCK --> TRACKER_SAFE_STAND : 操作员手动急停/中止
    RELEASE_HOLD --> TRACKER_SAFE_STAND : 稳态锁存完成 或 操作员中止
```

### 各状态精确行为（逐项消除 v1.0 缺陷）
1. **`VISION_TRACK`（D435i 局部几何主控）**：直接输出 `torso_link` 系最新几何拟合位姿；若单帧偶发丢检（`< 0.4 s`），短时复用世界系缓存快照经最新位姿投影兜底；超过 `0.4 s` 则切入安全站立。
2. **`BLIND_FK_LOCK`（近胸盲区掌心 FK 接管）**：
   - **进入阈值严格对齐 `trainer.py` L1569–1573**：`contact_intent (ref_cmd_36[35]) > 0.5` 且 `|obj_pos_b| < 0.36 m`（同步记录双掌间距作日志诊断，避免额外门限造成该切不切）；
   - 输出 `estimate_box_pose_b_from_palms(q)`（左掌相对 `wrist_yaw_link` `[0.1065, -0.019, 0.0]`，右掌 `[0.1065, +0.019, 0.0]`）；硬切换 vs 3~5 帧滑窗过渡在 Stage 0 对比实测确定。
3. **`RELEASE_HOLD`（彻底消除松手死区）**：
   - 一旦 `contact_intent < 0.25`，**当帧立刻退出 `BLIND_FK_LOCK`**（绝不在脱手后继续拿空手掌心当箱子坐标！）；
   - 在退出的瞬间，将最后一帧有效 FK 位姿经最新 $T_{W \leftarrow \text{torso}}$ 投影到地面平面（锁定 $z_W = 0.14\text{ m}$、`roll = pitch = 0`）作为世界系静态快照，再每帧投影回 `torso_link` 喂给策略，直至 D435i 重新稳定锁定箱体（≥3~5 帧）后平滑切回 `VISION_TRACK`。
4. **`TRACKER_SAFE_STAND`（替代原开环 `GRASP_ABORT`，Tracker 始终在环）**：
   - **严禁脱离 Tracker 跑 0.8 s 纯 PD 开环插值起身**！
   - 任何中止/异常撤出均保持 **50 Hz `Tracker` 在环维持双足动平衡**：复用 `policy_runner.py` L1204–1215 经过验证的锁存斜坡机制——将当前执行命令 `v_ref/w_ref` 在 `12` 步内衰减归零、`contact` 置 `0`，`q_ref` 按 `40` 步余弦斜坡平滑拉向对称站姿 `_build_stand_cmd_bfs` / `default_joint_pos`，让 Tracker 自己站稳。
   - **首次实机策略**：该安全恢复先在 Stage 0 MuJoCo 中充分压测（含弯腰推箱场景）；**首轮真机测试仅允许操作员遥控/键盘手动触发，暂不开启基于视觉误检的自动触发**。

---

## 六、 模型导出、数值对齐与 Orin NX 资源预算（待实机实测项均明确标注）

### 6.1 `Tracker`（CPU ONNXRuntime FP32）导出规范
- 直接复用仓库已有导出脚本 [export_policy_onnx.py](file:///d:/robot/rework/fusion/scripts/sim2sim/export_policy_onnx.py)（默认 **`opset_version=17`**，TensorRT 8.5 与 ONNXRuntime 均支持，导出 `raw_action` 并自动验证与 PyTorch `max_abs_err < 1e-5`）。
- 导出时一并导出元数据 JSON：`joint_names`、`default_joint_pos`、`action_scale`、`kp`、`kd`、`effort_limit`（真机严禁硬编码增益，必须与 `tracker.pt` 绑定）。
- 上板后优先实测 Orin NX CPU 绑定 2 核跑 `B=1` FP32 推理耗时（目标 `< 2 ms`）；若实测显著 `> 4 ms` 再退回与 Generator 同进程 GPU TRT 方案。

### 6.2 `Generator`（GPU TensorRT 8.5 FP16 + 纯 NumPy 调度器）完整迁移清单
迁移 `generator_54d_v4.ckpt` 不止是导出神经网络，必须完整等价复现 [sugar_il_wrapper.py](file:///d:/robot/rework/fusion/source/sugar_il/sugar_il/wrapper/sugar_il_wrapper.py) 与 [generator.py](file:///d:/robot/rework/fusion/source/sugar_il/sugar_il/policy/generator.py) 的 5 个部件（板端零新版 PyTorch / `diffusers` 依赖）：
1. **权重提取**：检查 `cfg.training.use_ema` 与 `state_dicts['ema_model']`，优先加载 EMA 权重；
2. **ONNX 导出（`opset=17`）→ 板端 `trtexec --fp16`**：导出 `obs_encoder` 与单步去噪 `TransformerForActionDiffusion(sample, timestep, cond)`（静态 Batch=1，形状完全固定，便于 TRT 8.5 极致优化）；
3. **纯 NumPy `LinearNormalizer`**：将 `normalizer.state_dict()` 中 `obs`（`obj_pos_b`, `obj_ori_b`, `target_obj_pos_b`, `target_obj_ori_b`, `last_action`）与 `action` 的 `scale / offset` 导出为 `.npz`，在板端纯 NumPy 执行精确归一化/反归一化；
4. **纯 NumPy `DDIMScheduler`**：严格复刻训练配置（`num_train_timesteps=50`、`beta_start=1e-4`、`beta_end=0.02`、`beta_schedule=squaredcos_cap_v2`、`clip_sample=True`、`set_alpha_to_one=True`、`steps_offset=0`、`prediction_type=epsilon`、`timestep_spacing=leading`、`num_inference_steps=16`）；
5. **输出后处理**：截取最后 `n_action_steps=8` 步，复刻 `F.interpolate(..., mode='linear', align_corners=True)` 完成 `10 Hz → 50 Hz`（`DOWNSAMPLE_RATE=5`）线性插值输出 `(36, 36)` 轨迹块。
- **强制数值验收**：固定随机噪声 `torch.randn`，用同一批 MuJoCo 录制观测对比板端 `TRT 8.5 + NumPy` 与开发机 PyTorch 逐段输出（归一化、编码、16 步 DDIM 每步、最终 36×36 轨迹块），确认误差在 FP16 容许界内且闭环轨迹无漂移。

### 6.3 Jetson Orin NX（总 `15 GiB` / 可用 `13 GiB`）目标资源预算（⚠️ 以下为估计值，须在 Stage 2 上板实测标定）

| 模块 / 进程 | 硬件绑定 | 频率 | 单次耗时目标（估计） | CPU / GPU 占用估计 | 内存预算估计 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Tracker` 510-D + `PolicyRuntime`** | CPU 核 0~1（`SCHED_FIFO`，ONNXRuntime FP32） | **50 Hz** | `< 2.0 ms`（待实测） | CPU ~0.5 核 / GPU `0%` | `~0.25 GiB` |
| **`unitree_sdk2` DDS 通信 + `SafetyGuard`** | CPU 核 2（实时优先） | 50~500 Hz | `< 0.5 ms` | CPU ~0.3 核 | `~0.15 GiB` |
| **`Generator` 54-D（16 步 DDIM）** | GPU（TRT 8.5 FP16）+ CPU 核 3 | **2.5 Hz**（固定） | `40~80 ms`（待实测） | GPU ~25%（间歇） | `~0.85 GiB` |
| **纯深度几何箱体检测（零 YOLO）** | CPU 核 4~5（Open3D / NumPy） | **30 Hz** | `5~12 ms`（待实测） | CPU ~1.0 核 / GPU `0%` | `~0.35 GiB` |
| **Mid-360 `FAST-LIO2`（C++ 独立进程）** | CPU 核 6~7 | 10 Hz | `10~18 ms`（待实测） | CPU ~1.5 核 / GPU `0%` | `~0.55 GiB` |
| **RealSense 驱动 + 系统 / `.npz` 日志** | 共享核 | 30 Hz | — | CPU ~0.8 核 | `~1.20 GiB` |
| **合计（无 YOLO 首测版）** | **8 核 ARM + Orin NX GPU** | — | **控制端到端 `< 15 ms`** | **CPU ~50% / GPU ~25%** | **`~3.35 / 13 GiB 可用`** |

---

## 七、 本体底层控制与上机安全护栏（强制继承自硬件指南）

完整继承并落盘执行 [SIM2REAL_HARDWARE_GUIDE.md](file:///d:/robot/rework/fusion/docs/SIM2REAL_HARDWARE_GUIDE.md#L341-L345) 第 5.1 节与第 7 节安全红线：

1. **运控权切换**：上电后必须确认进入调试模式或通过宇树 `MotionSwitcher` 客户端正式释放官方运控后，方可下发底层 29-DoF `LowCmd`（严禁双控制器争抢力矩指令）。
2. **参数唯一真源**：`kp / kd / default_joint_pos / action_scale / effort_limit` 一律从 `tracker.pt`（或同步导出的伴随 JSON）读取，严禁在部署脚本手写魔数。
3. **SDK ↔ Policy 关节序置换**：严格执行 `sdk_to_policy`（读观测）与 `policy_to_sdk`（发指令）双向 29-DoF 置换，悬空逐关节微幅点动验收后方可落地。
4. **上电平滑接入**：切入策略前用 `2 ~ 3 s` 余弦插值将关节从当前位置平滑拉至 `default_joint_pos`，严禁阶跃发令。
5. **非对称姿态与软限位保护**：
   - 关节软限位裁剪在 `0.9 × joint_limit` 内；
   - **非对称倾角截断**：侧倾 `|Roll| > 45°`、后仰 `Pitch < -35°`、**前倾 `Pitch > 95°`**（正常弯腰捡地箱骨盆前倾可达 `70°~85°`，严禁用 `40°` 对称截断！）或支撑腿 FK 骨盆高度 **`< 0.36 m`**（Stage 0 实测放 `0.28 m` 矮箱深蹲最低达 `~0.43 m`，若设 `0.45 m` 会误触发，故标定为 `0.36 m`）时，立刻切断策略输出并切入**安全阻尼模式（`kp = 0`，适度 `kd`）**。
6. **通信与感知看门狗**：`LowState` 超时 `> 40 ms` 立刻切安全阻尼；视觉/LIO 丢帧超限时按第 5 节切入 `TRACKER_SAFE_STAND`。
7. **物理急停与吊架**：实机全过程必须配备吊架（Gantry）保护与专人手持物理急停遥控器。

---

## 八、 修订后的严谨分阶段实施与验收路线

严格按审阅后的依赖顺序推进，每一阶段不达标绝不进入下一阶段：

```mermaid
flowchart LR
    P1["Phase 1: 抽取共用 PolicyRuntime<br/>补全 run_sim2sim 相机延迟/ZOH CLI"] --> P2["Phase 2 (Stage 0 门禁):<br/>MuJoCo 渲染虚拟 D435 深度图<br/>跑真实几何感知 + 延迟/ZOH + 盲区FK<br/>+ 异步 Generator 延迟对齐，复跑 S1-S6"]
    P2 --> P3["Phase 3: 模型导出与板端数值对齐<br/>Tracker(CPU ONNX) + Generator(TRT 8.5)<br/>逐段比对 PyTorch + 实测 Orin 耗时"]
    P3 --> P4["Phase 4: 宇树原生运控遥控行走<br/>零 RL 风险独立验证 Mid-360 倒装、<br/>FAST-LIO2、纯深度几何与标定"]
    P4 --> P5["Phase 5: 吊架 Level 1-2<br/>悬空 29-DoF 映射/护栏 +<br/>落地 Tracker 固定站立 + 前方真箱"]
    P5 --> P6["Phase 6: 完整自主闭环<br/>前方 0.5~1.2m / 0.40→0.75kg<br/>操作员随时可中止"]
```

### 各阶段可执行验收标准

1. **Phase 1 — 抽取 `PolicyRuntime` & 补全 CLI**：
   - 从 `policy_runner.py` 抽离 `PolicyRuntime` 类，回归 `test_mujoco_sim2sim.py` 与原 S1–S6 全通过；
   - 给 `run_sim2sim.py` 暴露 `--cam_delay_steps`、`--cam_zoh_period`、`--gen_async_delay_steps` 参数。
2. **Phase 2（Stage 0 上机前置硬门禁）— MuJoCo 虚拟真实深度图闭环验证**：
   - 在 MuJoCo 的 `d435_link` 位姿上直接挂载虚拟深度相机（原生 `87°×58°` 视锥，真实包含机器人双臂与胸口遮挡！），渲染深度图输入**真实的纯深度几何检测代码**（不再用“真值+高斯噪声”替代）；
   - 同时叠加 `20 ms` 动作延迟、`40 ms / 25 Hz` 相机延迟与 ZOH、`BLIND_FK_LOCK`（`< 0.36 m`）、`RELEASE_HOLD` 地面投影、异步 Generator `60 ms` 推理延迟相位对齐，以及 `TRACKER_SAFE_STAND` 弯腰推箱安全退出；
   - **门禁标准**：`S1–S4` 与 `S6` 全部通关无摔倒、无死区抽搐；若需测 `1.00 kg` 重箱，先在此阶段通过 `--obj_mass_kg 1.0` 压测。
3. **Phase 3 — 板端导出、数值对齐与实测性能基准**：
   - 开发机导出 `Tracker` ONNX（`opset=17`）与 `Generator` 骨干 ONNX + NumPy 权重包；
   - 上 Orin NX 编译 TensorRT 8.5.2 FP16 `.engine`，用录制观测与 PyTorch 逐段数值比对，并**实测** `Tracker (CPU)`、`Generator (GPU)`、几何检测与 `FAST-LIO2` 的真实耗时与内存，回填覆盖第 6.3 节估计表。
4. **Phase 4 — 宇树原生运控遥控行走（零 RL 风险验证感知与标定）**：
   - 保持宇树原厂运控，由操作员用遥控器控制机器人静站与慢速行走，彻底解耦底层控制风险：
     - **实测 Mid-360 倒装**：核实原始点云地面是否在 $z \approx +1.2\text{ m}$；验收 `FAST-LIO2` 重力对齐、本体裁剪与走一圈闭环漂移（目标 `< 3 cm`）；
     - **零工具外参复核**：用深度图地面 RANSAC 平面对比 `pelvis IMU + 腿/腰 FK`，标定 $\Delta T_{\text{d435\_calib}}$；
     - **感知精度验收**：在标定阶段临时贴 AprilTag / 卷尺作真值基准（不违背运行时无码），核实静态与步态振动下纯深度几何 `obj_pos_b` 误差 `< 2 cm` / 航向 `< 3°`，并核验近胸贴合处 `estimate_box_pose_b_from_palms` 与卷尺真值偏差 `< 2 cm`。
5. **Phase 5 — 吊架 Level 1~3（解耦底层控制）**：
   - **Level 1（悬空）**：释放宇树运控，低增益逐关节核验 `0..28` 映射、转向与 `default_joint_pos`；手动模拟非对称倾角超限与 `LowState` 断联，确认切阻尼生效。
   - **Level 2（落地纯站立）**：仅运行 `Tracker` + 固定站立指令，确认 `30 s` 无踮脚/踝腕自激抖动。
   - **Level 3（落地站立 + 前方放真箱，不开 Generator）**：保持 `Tracker` 固定站立，人工在前方 `0.5~1.2 m` 移动真实纸箱，实时录包核验 `VISION_TRACK` 读数稳定、无异常跳变、50 Hz 控制周期无超期。
6. **Phase 6 — 吊架完整自主闭环（Level 4）**：
   - 接入异步 `Generator`（2.5 Hz），箱体摆放在已验证的前方工作区：**`x ∈ [0.50, 1.20] m`、横向 `±0.35 m`、`0.34 m` 边沿前进方向（`yaw ≈ 0°`）**；
   - 按 **`0.40 kg`（空箱）→ `0.75 kg`（标称质量）** 梯度推进（`1.00 kg` 仅在 Stage 0 通过后测试）；操作员全程握持急停并可在抓取前随时触发 `TRACKER_SAFE_STAND`；全量落盘 `.npz` 供离线复盘。

---

## 九、 确认清单（已按审阅建议收敛，确认即启动 Phase 1）

1. **视觉首测路线**：首测采用**纯深度几何顶面矩形拟合（零 YOLO、利用 D435i 原生 `87°×58°` 深度视场、L-Shape 作兜底）**，杂乱场景后续再按需叠加 `YOLO11n-seg`；
2. **纸箱首测规格**：固定 **`0.34 × 0.30 × 0.28 m`**，首测质量 **`0.40 ~ 0.75 kg`**；
3. **软件中间件架构**：50 Hz 控制主进程**纯 `unitree_sdk2` 不接 ROS**，`Tracker` 先走 CPU ONNXRuntime FP32 避开跨进程 GPU 抢占；`FAST-LIO2` 放独立进程经本地 UDP 输出 10 Hz $T_{W \leftarrow \text{torso}}$（请问 `FAST-LIO2` 您更倾向 **ROS 1 Noetic** 还是 **ROS 2 Foxy 隔离域**？两者在架构上无缝兼容，仅影响驱动编译与启动脚本）。

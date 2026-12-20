# Fusion G1 实机基础环境、视觉及 Sim2Real 常见问题测试文档

> **Gemini 335 更新**　以下旧版 D435i 的开流、标定和切流记录仅作历史参考。35° 支架的现行步骤见 G1_REAL_STEPS.md。相机服务保持运行，实机图像与日志只存本地。悬空取流通过不能代替落地标定、箱心尺量或实机放行。


- **测试日期**：2026-12-15（注：PC2 系统时钟当前为 `2023-03-16`，未校时）
- **被测设备**：Unitree G1 EDU U2 PC2（`unitree@192.168.123.164`，NVIDIA Orin NX 16GB，Ubuntu 20.04.6，L4T R35.3.1 / JetPack 5.1.1，CUDA 11.4，TensorRT 8.5.2.2）
- **被测代码版本**：`feat/g1-depth-latency`（`13261d948b660b93e8c484a3505338b811d2f300`），远端目录 `/home/unitree/fusion-run.7kfE7i/fusion-g1-runner`
- **参考手册**：`G1_REAL_STEPS.html`（本次严格限定在**只读与离线范围**，覆盖 Step 1～4 及 Sim2Real 无动作专项检查；**全程未发送 `LowCmd`、未释放原厂运动控制权、机器人未移动**）

---

## 一、执行摘要与当前环境状态

### 1.1 已完成事项
1. **代码与模型包校验（Step 1）通过**：本地 `fusion-g1-runner.tar.gz` 与 PC2 `~/fusion-run.7kfE7i` SHA256 完全一致（`3b4d76a4...9c2ad23`），包内 31 个文件 `SHA256SUMS` 全部 `OK`。
2. **PC2 Python 3.8 独立运行环境已离线安装完成**：在 `/home/unitree/fusion-venv`（总占用 `370 MB`，系统盘剩余 `1.8 TB`）完成全部 10 项核心依赖安装与硬件导入验证，不污染系统 Ubuntu/ROS 与现有 `miniconda3`/`g1-sdk311`：
   - 激活方式（PC2 终端 A，**不要加载 ROS 工作空间**）：
     ```bash
     source ~/fusion-venv/bin/activate
     export G1_IFACE=eth0
     cd /home/unitree/fusion-run.7kfE7i/fusion-g1-runner
     ```
   - 已安装/继承版本：`Python 3.8.10`、`numpy 1.23.5`、`scipy 1.10.1`、`PyYAML 5.3.1`、`cv2 4.2.0`、`onnxruntime 1.19.2`、`tensorrt 8.5.2.2`、`pycuda 2024.1.2`、`pyrealsense2 2.55.1.6486`、`cyclonedds 0.10.2`、`unitree_sdk2py 1.0.1`。
3. **已验证可正常通过的核心模块**：
   - `rt/lowstate` 稳态接收 `1041.7 Hz`（`P99 dt = 1.18 ms`，29 关节无故障，`48.0–48.5 V`，最高温度 `43 °C`）；
   - `tracker_510d.onnx`（ONNXRuntime CPU，500 次）：`median = 1.627 ms`，**`P99 = 1.826 ms`**（优于 `< 3.5 ms` 预算）；
   - `bash run_real.sh dry-hanging`：**通过**（`passed=true`、`ticks=200`、`handoff_max_deg=0.0°`、`compute_p99_ms=4.55 ms`）；
   - `yoloe-11s-seg.onnx`：TensorRT 8.5.2 FP16 编译通过（纯 GPU `5.31 ms`，端到端 `18.99 ms`），实景精准分割纸箱（`score=0.654`）且对相邻大型白色泡沫块 **0 误检**；ONNXRuntime CPU 单帧 `324.7 ms`；
   - `generator_denoiser_step.onnx`：TensorRT 8.5.2 FP16 编译通过（单步 `mean = 4.78 ms`，`P99 = 4.81 ms`）；
   - D435i 硬件连接于 **USB 3.2 (5000M)**，深度有效像素率 `92.7%–94.6%`，在 RSUSB 模式下（`librealsense2 2.50.0`）Depth+Color 对齐 `30/30` 同步，最大时间差 `0.0186 ms`。

### 1.2 当前全部问题汇总表（按严重度分级）

| 编号 | 级别 | 类别 | 问题简述 | 当前状态 | 阻塞阶段 |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **ISS-01** | **P0** | 模型/TRT | `generator_obs_encoder.onnx` 含 opset 17 `LayerNormalization`，**TensorRT 8.5.2 无法解析** | 待上游重导 | Step 2 `check` / Step 10 |
| **ISS-02** | **P0** | 视觉代码 | `deploy_g1_onboard.py` 相机线程首帧 `wait_for_frames(timeout_ms=200)` 过短（实测首帧 `601.3 ms`），导致 `run_real.sh vision` 必报 `camera_worker(RuntimeError)` | 待上游修代码 | Step 4 `vision` / Step 9–10 |
| **ISS-03** | **P0** | 视觉系统 | `/unitree/module/video_hub_pc4/videohub_pc4 /dev/video4` 占号导致 D435i RGB 被拆至 `/dev/video5 + /dev/video10`，V4L2 丢失硬件时间戳（`c_dom=system_time != d_dom=global_time`，同步率 `0/20`） | 待现场停服务/复测 | Step 4 `vision` / Step 9–10 |
| **ISS-04** | **P0** | 单元测试 | `tests/test_depth_equivalence.py` 在 **ARM64** 上因 C++ `cKDTree` FMA 1-ULP 舍入差异必败 1/11（`scipy 1.3.3` 与 `1.10.1` 均复现） | 待上游修测试 | Step 2 `check` |
| **ISS-05** | **P0** | 视觉外参+代码 | 实机 D435i 地面倾角偏差 `2.7°–3.6°`（门限 `< 1.0°`）、高度误差 `+1.86 cm`（门限 `< 1.5 cm`）；**且 `calibrate_d435_from_ground_plane()` 建议修正角符号取反** | 待修符号+实机标定 | Step 3 `ground` / Step 4+ |
| **ISS-06** | **P1** | 实时性/算力 | 未开 `jetson_clocks`（`schedutil` 调频）时：模拟深度首轮 `max=12.35 ms`（超 `12 ms`）；50 Hz 并发深度时 `compute P99=7.12 ms`（超 `5 ms`）；Generator 16 步估测 `77.84 ms`（距 `80 ms` 仅余 `2.16 ms`） | 待开 `jetson_clocks` 实测 | Step 2 `check` / Step 9–10 |
| **ISS-07** | **P1** | 硬件配置 | 本机装配 **BrainCo 灵巧手**（`/dev/ttyCH343USB0/1`），与配置假设的 **170 g 被动橡胶手**及手掌 FK 偏置不一致 | 待确认/标定 | Step 7～10（运动与抓取） |
| **ISS-08** | **P1** | 固件协议 | 工程使用 `MotionSwitcher.ReleaseMode() + rt/lowcmd`，但本机 `g1-bringup` 存在新固件 `API 7110 (SwitchToUserCtrl) + rt/user_lowcmd` 测试脚本，需确认本机低层接管协议 | 动机前必查 | Step 7～10（实机控制） |
| **ISS-09** | **P1** | 视觉视野 | D435i Color 对齐到 Depth 后仅覆盖中央 **`36.9%`** 像素，地面最近可见边界 `X_min = 0.52 m`，在手册建议的 `(0.55, 0) m` 处纸箱近边紧贴 RGB 下沿盲区 | 现场摆位注意 | Step 4 `vision` / Step 9–10 |
| **ISS-10** | **P2** | 环境/依赖 | 系统 `/usr/bin/python3` 原缺 4 个依赖（**已通过 `~/fusion-venv` 解决**）；但现有 `miniconda3` Python 3.11 无法兼容 JetPack 5.1.1 TensorRT 8.5.2 | **已解决** (`~/fusion-venv`) | Step 2～10 |
| **ISS-11** | **P2** | 系统/网络 | Linux UDP 接收缓冲 `net.core.rmem_max = 208 KB` 偏小；用户无 `SCHED_FIFO` 实时优先级（`ulimit -r = 0`）；系统时钟落后 3.75 年（`2023-03-16`）；PC2 默认路由走 `eth0` 无外网 | 建议优化 | Step 5～10 |
| **ISS-12** | **P1** | 定位前置 | ROS 2 Foxy `livox_ros_driver2 v1.2.4` 与 `fast_lio` **已安装至 `~/fusion_ros2_ws`（20 MB）**；但实测 Mid-360（`192.168.123.120`）当前处于 `SAMPLING` 模式，点云与 IMU 目标 IP 指向 **PC1（`192.168.123.161:56301/56401`）** 而非 PC2（`.164`），导致 PC2 侧 `run_real.sh localization` 收不到点云 | **软件已装，待切换雷达目标 IP** | Step 5～6 / Step 10 |

---

## 二、当前已发现问题的详细根因与修复方案

### ISS-01（P0）：`generator_obs_encoder.onnx` 不兼容 TensorRT 8.5.2
- **现象**：运行 `trtexec --onnx=generator_obs_encoder.onnx --fp16` 立即退出（exit code 1）：
  ```text
  [I] [TRT] Opset version: 17
  [I] [TRT] No importer registered for op: LayerNormalization. Attempting to import as plugin.
  [E] [TRT] While parsing node number 29 [LayerNormalization -> "/obs_encoder/obj_state_net/obj_state_net.1/LayerNormalization_output_0"]
  [E] [TRT] Assertion failed: creator && "Plugin not found, are the plugin name, version, and namespace correct?"
  ```
- **根因**：TensorRT 官方从 **8.6** 才开始原生支持 ONNX opset 17 的 `LayerNormalization` 算子，而 Orin NX JetPack 5.1.1 搭载的是 **TensorRT 8.5.2**。相比之下，`generator_denoiser_step.onnx` 内部使用拆解后的 `Pow + ReduceMean + Add + Sqrt + Div + Mul`（RMSNorm），因此 TRT 8.5.2 可正常解析编译。
- **影响**：即使环境依赖全部齐全，`bash run_real.sh check` 调用 `build_trt85_engines.sh` 时必然失败，无法生成 `orin_pass.json`。
- **修复方案**：
  - 在上游开发机导出 `generator_obs_encoder.onnx` 时改为 **`opset_version=16`**（PyTorch 在 opset <= 16 下会自动将 `nn.LayerNorm` 拆解为基础算子），或手动替换 `LayerNorm` 拆解实现；重新打包并更新 `SHA256SUMS`。
  - 补充实测数据：`generator_obs_encoder.onnx` 输入仅 `[1, 1, 54]`，在 ONNXRuntime CPU 上单次仅 **`0.084 ms`**（`P99 = 0.098 ms`），导出为 opset 16 后在 TRT 8.5.2 下编译将秒级完成且延迟极低。

### ISS-02（P0）：`RealSenseDepthThread._loop()` 首帧 `wait_for_frames(timeout_ms=200)` 导致 `vision` 必崩
- **现象**：在 `~/fusion-venv` 中运行 `bash run_real.sh vision`，数秒内报错退出：
  ```text
  STOP: camera_worker(RuntimeError)
  ```
- **复现定位**：直接用 `pyrealsense2 2.55.1.6486` 复现 `RealSenseDepthThread.start()` 的双流配置（Depth `424×240 Z16 @ 30fps` + Color `640×480 RGB8 @ 30fps`）：
  - `pipe.start(cfg)` 耗时 `91.2 ms`；
  - **第 1 帧等待耗时实测 `601.3 ms`**（硬件 ISP/曝光初始化），直接触发 `RuntimeError: Frame didn't arrive within 200`；
  - 稳态后续帧（`i = 1..24`）等待耗时为 **`30.6 ms`（最大 `31.2 ms`）**。
- **修复方案**：修改 `scripts/sim2real/deploy_g1_onboard.py` 中 `RealSenseDepthThread._loop()`，首帧就绪前使用 `timeout_ms=2000`（如 `timeout_ms = 200 if self._frame_ready.is_set() else 2000`），同时建议在 `self.error` 中保留 `str(exc)` 便于现场排错。

### ISS-03（P0）：`videohub_pc4` 占号导致 D435i Color 失去 V4L2 硬件时间戳（RGB-D 同步率 `0/20`）
- **现象**：即使将首帧超时放宽到 `2000 ms`，在 `pyrealsense2 2.55.1`（V4L2 后端）下实测：
  ```text
  i= 5: d_dom=timestamp_domain.global_time  c_dom=timestamp_domain.system_time  dt=11.0491 ms
  i=24: d_dom=timestamp_domain.global_time  c_dom=timestamp_domain.system_time  dt=15.9390 ms
  synced = 0 / 20
  ```
  因 `RealSenseDepthThread` 严格校验 `color.get_frame_timestamp_domain() == d_frame.get_frame_timestamp_domain()`，导致 **100% 彩色帧被丢弃**，`vision` 即使不崩也会在 10 秒后超时。
- **根因**：
  - Linux `uvcvideo` / `librealsense` V4L2 后端通过相邻编号 `/dev/videoN` 与 `/dev/video(N+1)` 成对读取 UVC 硬件元数据。
  - 系统后台服务 `/unitree/module/video_hub_pc4/videohub_pc4 /dev/video4` 占用了 `/dev/video4`，导致本机 D435i 节点变为：
    - Depth：`/dev/video0` + `/dev/video1`（相邻 -> 正常读到 `global_time`）
    - IR：`/dev/video2` + `/dev/video3`（相邻）
    - **Color**：`/dev/video5` + **`/dev/video10`**（`/dev/video6` 被腕部相机 `Abham Image` 占用 -> 元数据配对失败 -> 退化为 `system_time`！）
  - **对照验证**：使用板端 `/opt/ros/noetic/lib/aarch64-linux-gnu/librealsense2.so.2.50.0`（走 RSUSB 直接解析 USB 包头，不依赖 `/dev/videoN+1`）实测，Depth 与 Color **均为 `Global Time`**，30 帧全部同步（`30/30`），最大时间差仅 **`0.0186 ms`**。
- **修复方案（二选一）**：
  1. **推荐（符合手册要求）**：按手册“关闭占用 D435i 的程序”，先停止 `videohub_pc4` 服务并复位/重插 D435i USB，确认 `/dev/video4` 为 D435i Color、`/dev/video5` 为其元数据节点后复测；
  2. **备选**：在 PC2 上从 `librealsense` 源码以 `-DFORCE_RSUSB_BACKEND=ON -DBUILD_PYTHON_BINDINGS=ON` 编译安装 RSUSB 版 `pyrealsense2` 进 `~/fusion-venv`（但仍建议停掉 `videohub_pc4` 避免带宽与设备争抢）。

### ISS-04（P0）：`tests/test_depth_equivalence.py` 在 ARM64 上因 FMA 1-ULP 舍入差异必败
- **现象**：`test_onboard_faults`（28/28）、`test_yoloe_pickup`（5/5）、`test_real_entry`（15/15）全部通过，但 `test_depth_equivalence.py` 在 `scipy 1.3.3` 和升级后的 `scipy 1.10.1` 下均稳定失败 1/11（`test_diagonal_radius_rounding_matches_kdtree`）。
- **根因**：对恰好归一化到 `||p|| == 0.055` 的 100 个三维向量，以 `samples[2] = [-0.01885639, 0.0347983, -0.03819051]` 为例：
  - NumPy `_neighbor_distances_sq`（非融合 `x*x + y*y + z*z`）算得 `0.003025 == 0.055**2`（差 `0.0`），判定连通 `[0, 0]`；
  - ARM64 上 GCC 为 `scipy.spatial.cKDTree` 编译的距离循环启用了 **ARMv8 FMA (`fmadd`)**，在恰好 `0.055` 处结果大 1 ULP（`~4.3e-19`），`cKDTree.query_pairs(0.055)` 返回空集 `[0, 1]`。
- **修复方案**：这是跨架构（x86_64 vs aarch64 FMA）在精确数学边界做零容差等价断言导致的测试缺陷，而非算法错误。建议在 `test_depth_equivalence.py` 中对随机边界测试点使用 `np.nextafter(0.055, 0)` / `np.nextafter(0.055, 1)` 错开 1～2 ULP，或容许 `|d - r| <= 1e-15` 的边界点。

### ISS-05（P0）：D435i 实机地面外参未达标 + `calibrate_d435_from_ground_plane()` 建议角符号反转 Bug
- **实测数据**：
  - 早期悬空状态下实测：`tilt = 3.578°`、`height_err = -6.72 cm`；
  - 落地稳定站立后使用原版 `bash run_real.sh ground` 连续 20 帧实测：
    - 单帧输出：`valid=true`，`num_inliers=6194`，`measured_floor_z=-0.7900 m`，`fk_floor_z=-0.8086 m`，**`height_error_m = +0.0186 m`**（超 `< 0.015 m` 门限），**`tilt_error_deg = 2.717°`**（超 `< 1.0°` 门限）；
    - 20 帧均值±标准差：`tilt = 2.752 ± 0.242°`，`height_err = +2.07 ± 0.25 cm`（稳定复现，非偶然噪声）。
- **发现代码符号 Bug**：
  - 在 `scripts/sim2real/depth_box_perception.py` 中：
    ```python
    d_pitch = float(math.atan2(normal[0], normal[2]))
    d_roll = float(-math.atan2(normal[1], normal[2]))
    ```
  - 实测验证（对 `tilt = 3.578°`，脚本输出 `suggested = (+0.698°, -3.510°)`）：
    - 按脚本输出**正号**填入 `calib_delta_rpy_deg = [+0.698, -3.510, 0]`：`tilt` **恶化翻倍至 `6.874°`**；
    - **取反**填入 `calib_delta_rpy_deg = [-0.698, +3.510, 0]`：`tilt` **收敛至 `0.265°`**（俯仰残差仅 `+0.017°`）！
  - 此外 `build_d435_optical_to_torso()` 将 `T_calib` 乘在已下倾 `47.6°` 的相机坐标系右侧（`T_TORSO_D435_LINK @ T_calib`），导致 `calib_roll` 与 `yaw` 耦合、残留约 `1 - cos(47.6°) ≈ 33%` 的滚转残差。
- **修复方案**：
  1. 在 `depth_box_perception.py` 中修正 `d_pitch = -math.atan2(normal[0], normal[2])` 与 `d_roll` 符号（或将 `T_calib` 左乘在躯干水平系下）；
  2. 在机器人落地稳定站立、清空前方白色泡沫块与纸箱、确认地面为硬质平地（泡沫地垫会带来约 1–2 cm 高度压缩/偏差）后，重新标定并填入 `g1edu_u2_v6_onboard.yaml` 的 `calib_delta_rpy_deg`（预计俯仰角需补偿约 `+2.6°～+3.0°`）。

---

## 三、Sim2Real 常见问题实机无动作专项测试结果

以下 7 个维度均为人形机器人部署中最常见导致“仿真很稳、实机失控或误动作”的 Sim2Real 鸿沟，全部在 PC2 上完成只读实测与量化：

### 3.1 低层遥测质量、传感器噪声与零偏（Sim2Real 观测域差异）
在 `eth0`（DDS Domain 0）连续采集 3.0 秒稳态 `rt/lowstate`（剔除前 50 帧建链热身，共 `N = 3077` 帧）：

| 指标 | 实测值 | 仿真（MuJoCo 理想值） | Sim2Real 评估 |
| :--- | :--- | :--- | :---: |
| 采样频率与稳态周期 | `1041.7 Hz`；`dt` `P50=0.99 ms`、`P99=1.18 ms`、`max=3.27 ms`（`>5 ms` 为 `0`） | 严格固定步长 | ✅ 优秀（但**首次建链瞬间观测到 `33.94 ms` 间隔**，接近 `40 ms` 看门狗，需确保控制循环在稳态后再启动计时） |
| 电机状态/温升/母线电压 | 29 关节全部 `mode=1`，故障标志 `{0}`，最高温 `43 °C`，电压 `48.0–48.5 V` | 理想执行器 | ✅ 健康 |
| 关节角静止噪声 `q_std` | 中位数 `0.0005°`，最大 `0.0018°`（`left_wrist_roll`） | `0°` | ✅ 极低 |
| 关节速度静止噪声 `dq_std` | 中位数 `0.0081 rad/s`，最大 `0.0146 rad/s`（`waist_yaw`），峰值 `0.065 rad/s` | `0 rad/s` | ✅ 良好（对 PD `kd` 阻尼无明显高频抖动风险） |
| 骨盆 IMU 陀螺仪零偏与噪声 | 均值 `[-0.0034, +0.0075, -0.0040] rad/s`，标准差 `~0.0042 rad/s` | `0` | ✅ 正常（轻微零偏 `< 0.4°/s`） |
| 静止站立重力投影与倾角 | `proj_g = [0.0361, -0.0115, -0.9993]` (`|g|=1.0000`)；RPY `[+0.65°, +2.01°, -143.11°]` | `[0, 0, -1]` | ✅ 符号与坐标系方向完全正确 |

### 3.2 关节顺序映射、站姿偏差与策略干跑（Dry Policy Inference，无 `LowCmd`）
- **关节顺序核对**：`tracker_meta.json` 采用 **Isaac/Policy 关节顺序**（与 Unitree SDK `0..28` 顺序不同，`exact SDK order = False`），已验证 `deploy_g1_onboard.py` 通过 `build_joint_permutation` 做双向重排。
- **实机原厂 AI 站姿 vs 策略默认姿态 `default_joint_pos` 最大偏差**：
  - 腿部与腰部贴合良好：双膝差 `-4.42° / -3.94°`（实机 `+34°` vs 默认 `+38.3°`），其余下肢关节均 `< 3°`；
  - **双肘偏差最大：`+21.94° / +21.65°`**（原厂站立 `+56.3° / +56.0°` vs 策略默认 `+34.4°`），双肩俯仰差 `+5.0°`。
- **将实时实机 `LowState` 输入 `PolicyRuntime` + `tracker_510d.onnx` 干跑 5 步（不发指令）**：
  - 输出全部有限（无 `NaN`/`Inf`），实机当前站姿与策略原始输出均严格在 `soft_lower / soft_upper` 限位内（`True / True`）；
  - 第 5 步策略目标相对当前原厂站姿的主要变化：
    - `left/right_elbow_joint`：`-32.31° / -27.41°`（手臂向下方展开）
    - `left/right_shoulder_pitch_joint`：`-28.45° / -24.43°`（手臂向前摆起）
    - `left/right_hip_pitch_joint`：`-23.70° / -12.90°`（髋部前倾进入微蹲预备姿态）
  - **Sim2Real 提示**：Step 8 落地静站 `2.5 s` 软启动期间，双臂会有约 `30°` 幅度向前下摆、髋部会明显微蹲，交接瞬间必须保持前方净空并严密观察双掌（尤其是较长的灵巧手）是否发生干涉。

### 3.3 算力预算、并发线程抖动与 GIL 争抢（核心实时性 Sim2Real 风险）
在当前未开 `jetson_clocks`（`schedutil` 调频）且无实时调度权限（`ulimit -r = 0`）下实测：

| 负载场景 | 实测指标 | 项目门限 | 判定 |
| :--- | :--- | :---: | :---: |
| `tracker_510d.onnx` 单测（ORT CPU, 500 次） | `median = 1.63 ms`，**`P99 = 1.83 ms`**，`max = 1.86 ms` | `< 3.5 ms` | ✅ 通过 |
| 40 帧模拟深度 `sim_depth.npz`（`run_real.sh` 线程限制） | 冷态第 1 轮 **`max = 12.35 ms`**（第 5/18 帧超限）；热态第 2 轮 `max = 10.63 ms` | `< 12.0 ms` | ⚠️ **冷态超限** |
| **50 Hz 控制循环 + 后台 30 Hz 深度线程并发（200 ticks）** | `period P99 = 21.43 ms` (`max = 22.46 ms`)；**`compute P99 = 7.12 ms` (`max = 7.67 ms`)** | `compute P99 < 5.0 ms` | ❌ **并发超标 42%** |
| **Generator 16 步 DDIM 总耗时估算** | `obs_encoder` + NumPy 调度 `1.34 ms` + `16 × 4.78 ms`（TRT FP16）= **`77.84 ms`** | `< 80.0 ms` | ⚠️ **仅余 `2.16 ms` 裕量** |
| `yoloe-11s-seg` 推理（选箱期） | ONNXRuntime CPU **`324.7 ms`** vs TRT 8.5 FP16 端到端 **`18.99 ms`**（GPU `5.31 ms`） | 启动前选箱 | ✅ 建议后续切 `.engine` 提速 17 倍 |

- **Sim2Real 风险结论**：
  1. 在 `schedutil` 下，50 Hz Python 主循环与后台 30 Hz 深度处理线程共享 Python GIL 与 CPU 核心时，控制计算 `P99` 从孤立运行时的 `4.55 ms` 飙升至 **`7.12 ms`**（超出 `5.0 ms` 门限）；
  2. Generator TRT FP16 仅 `16 × 4.78 ms` 就占 `76.5 ms`，稍有调频或负载波动极易触发 `planner_timeout`（`> 80 ms`）。
  3. **必做优化**：测试前必须执行 **`sudo jetson_clocks`** 锁满 CPU/GPU/EMC 频率，关闭无关高负载后台（如 NoMachine / 冗余视频推流），并在开启 `jetson_clocks` 后复测 50 Hz 并发耗时与 Generator 耗时。

### 3.4 视觉 Sim2Real 鸿沟（真实 D435i 深度噪声、视场裁剪与地垫效应）
连续采集 20 帧真实 D435i 数据统计：
- **深度传感器参数**：`emitter_enabled = 1.0`、`laser_power = 150.0`、`auto_exposure = 1.0`、`color.auto_exposure_priority = 0.0`（帧率优先，设置健康）。
- **时域噪声与空洞（vs MuJoCo 零噪声深度）**：
  - 有效像素均值 `94.6%`，20 帧持续有效 `93.3%`，边缘闪烁像素 `1.97%`；
  - 像素深度时域标准差：**`P50 = 6.11 mm`，`P90 = 19.32 mm`，`P99 = 38.90 mm`**（真实深度噪声比仿真大一个量级，导致远距离 `1.4 m` 处纸箱顶面点云外接矩形偏大至 `38.4 × 34.8 cm`）。
- **相机出厂内参 vs 代码回退内参**：
  - 出厂深度内参 `fx = fy = 211.98`，代码默认 `fovy=58°` 回退值 `fx = fy = 216.49`，相差 `2.1%`（在 1 m 处对应 `~2.1 cm` 尺度误差）；因此运行中必须确保从相机实时读取出厂内参（当前 `RealSenseDepthThread.start()` 已读取，但若离线回放/调试需注意匹配）。
- **RGB-Depth 视场盲区（极易踩坑！）**：
  - D435i Color FOV（~`56°×43°`）远窄于 Depth FOV（~`90°×59°`），对齐到 `424×240` 深度图后仅中央 **`36.9%`** 区域（`u∈[95..319], v∈[31..198]`）有有效彩色像素，外圈全黑；
  - 投影到当前躯干地面坐标系，RGB 可见地面范围为 **`X ∈ [0.52, 2.13] m`**、`Y ∈ [-1.08, +1.22] m`；
  - **关键提示**：手册 Step 4 建议将 `34 × 30 × 28 cm` 纸箱摆在 `(0.55, 0) m`（箱体底面占 `X ∈ [0.38, 0.72] m`），此时箱体近地前沿紧贴 RGB 视野最下沿（`0.52 m`），若机身前倾或位置稍近可能导致 YOLOE 掩码被底部黑边裁切。建议实测 `vision` 时核对对齐彩色图，必要时适当放远至 `(0.65, 0) m` 左右。
- **泡沫地垫对 FK 地面高度的影响**：现场铺设有拼接泡沫地垫，落地站立时 `measured_floor_z` 比 `fk_floor_z` 高约 `+1.86–2.07 cm`（超出 `< 1.5 cm` 门限），部分来自地垫厚度/脚底压缩与 `2.7°` 相机俯仰误差叠加，标定外参前建议先在平整硬地验证。

### 3.5 末端手型与动力学失配（BrainCo 灵巧手 vs 被动橡胶手）
- **实测证据**：
  - 检测到双串口 `/dev/ttyCH343USB0`、`/dev/ttyCH343USB1` 及 `~/g1-bringup/brainco-hand-sdk`（目前无 ROS/DDS 发布者运行 `rt/brainco/*/state`，但物理硬件已安装）；
  - 静止站立实测 `waist_pitch` 静力矩 `+6.59 Nm`，双肩俯仰 `tau_est = +1.01 / +1.23 Nm`，双肘 `-0.62 / -0.57 Nm`；当前站姿双掌中心距 `palm_span_m = 0.4059 m`。
- **Sim2Real 风险**：
  - 当前策略与配置（`g1edu_u2_v6_onboard.yaml`）针对 **170 g/只被动橡胶手**训练和标定（`box_center_from_palm_mid_m = [0.1054, 0.0, 0.0962]`）；
  - BrainCo 灵巧手单只质量显著大于 170 g、质心更靠前、几何包络更长且存在手指防撞风险：
    1. 增大肩/肘/腰重力矩，可能导致站立与抬箱时手臂下垂、跟踪滞后；
    2. 改变真实抓握点与 `box_center_from_palm_mid_m`，影响 FK 触箱判定（`fk_entry_dist_m = 0.36 m`）与搬运中双掌估姿精度；
    3. 灵巧手指易在夹箱碰撞中损坏。
- **建议**：若计划做搬箱运动，优先更换回原厂被动橡胶手；若必须保留灵巧手，需先固定握拳/安全手势并重新实测标定 `box_center_from_palm_mid_m` 与重力补偿影响。

### 3.6 Linux 内核、DDS 缓冲与系统时钟配置
| 检查项 | PC2 当前值 | 推荐值 / 风险说明 |
| :--- | :--- | :--- |
| `net.core.rmem_max` / `wmem_max` | **`212992` (208 KB)** | CycloneDDS 与 Livox Mid-360 点云 UDP 突发建议 `>= 16 MB–26 MB`（`26214400`），208 KB 在高频点云+DDS 并发时易发生静默丢包 |
| `ulimit -r`（实时优先级） | **`0`** | `unitree` 用户无 `SCHED_FIFO` 权限，无法为 250 Hz `LowCmd` 发送线程或 50 Hz 控制线程提权防抢占 |
| 系统时钟 (`date`) | **`2023-03-16`** | 落后真实时间 3.75 年，导致日志文件名日期错乱；后续接入 ROS 2 / FAST-LIO 定位时若多端时间戳不同步将影响对齐与日志追溯 |
| CPU 调频策略 | `schedutil` | 必须改为 `sudo jetson_clocks`（`performance` 锁定最高频） |

### 3.7 低层控制权交接协议核对（动机前高危项）
- `deploy_g1_onboard.py` 采用经典 SDK2 模式：调用 `MotionSwitcherClient.ReleaseMode()` 释放原厂 `ai` 控制权后，向 **`rt/lowcmd`** 发布 250 Hz 指令。
- 本机 `~/g1-bringup/test_userctrl_7110_7111.py` 表明该机器人的固件支持/曾测试过宇树新版 **`LocoClient` API `7110 (SwitchToUserCtrl)` / `7111 (SwitchToInternalCtrl)` + `rt/user_lowcmd`** 流程。
- **Sim2Real / 实机风险**：若当前本机固件已禁用经典 `ReleaseMode() + rt/lowcmd` 或在释放后行为与旧版不同，Step 7 悬空测试会出现“发包无响应”或“原厂释放失败”。**进入第 7 步前必须由现场负责人核对本机固件版本号对应的官方底层控制通道。**

### 3.8 Step 5～6 定位链安装与只读联调结果
- **ROS 2 Foxy 定位包已离线编译安装完成**：位于 `/home/unitree/fusion_ros2_ws`（仅占用 **`20 MB`**）：
  - `livox_ros_driver2 v1.2.4`（匹配 PC2 预装 `Livox-SDK2` ABI，`MID360_config.json` 已配为 `host: 192.168.123.164`、`lidar: 192.168.123.120`）；
  - `fast_lio`（`ROS2` 分支 + `ikd-Tree`，已适配 Foxy 服务回调签名并补齐 `tf2_ros` 与 `PCL filters` 链接）；
  - 核验通过：`ros2 pkg prefix livox_ros_driver2`、`ros2 pkg prefix fast_lio`、`ros2 launch fast_lio mapping.launch.py --show-args`（支持 `config_path` / `config_file` / `rviz`）、`from livox_ros_driver2.msg import CustomMsg`，且确认 `/Odometry` `child_frame_id = "body"`（对应 `ODOM_FRAME=imu`）。
- **只读实机联调发现新问题（Mid-360 目标主机指向 PC1）**：
  - `ping 192.168.123.120` 正常（`0.92–2.81 ms`），本机 UDP 端口 `28510` 空闲；
  - 运行 `bash run_real.sh localization` 后 `livox_ros_driver2_node` 正常启动，但 15 秒内未收到点云/IMU（报 `STOP: Missing Livox CustomMsg or IMU`）；
  - 使用板端只读查询脚本 `~/g1-bringup/g1_mid360_status.py` 查询 `192.168.123.120:56100` 实测结果：
    - `product`: `DevType:Mid-360 FmType:App FmVer:35010108 BuildTime:2025/06/09`
    - `current_state`: `SAMPLING (0x01)`，`imu_enabled: enabled`
    - **`pointcloud_destination`: `192.168.123.161:56301`**（指向 **PC1**，非 PC2 `192.168.123.164`）
    - **`imu_destination`: `192.168.123.161:56401`**（指向 **PC1**，非 PC2 `192.168.123.164`）
  - **结论**：为避免干扰 PC1 原厂感知/运动服务，本次未主动改写雷达目标 IP。后续在 PC2 启用 Step 5 定位前，需先确认 PC1 是否占用 Mid-360，并将雷达数据目标 IP 切至 PC2 `192.168.123.164`（或确认是否通过 PC1 转发）。

---

## 四、分阶段整改与回归验收清单

### 阶段 1：上游开发机修复并重新打包（4 项代码/模型修改）
1. [ ] 以 **`opset_version=16`**（或拆解 `LayerNormalization`）重新导出 `generator_obs_encoder.onnx`，确保在 TensorRT 8.5.2 下 `trtexec --fp16` 通过。
2. [ ] 修改 `scripts/sim2real/deploy_g1_onboard.py`：`RealSenseDepthThread._loop()` 首帧 `wait_for_frames` 放宽至 `2000 ms`（稳态保持 `200 ms`），并在 `self.error` 中打印异常详情。
3. [ ] 修改 `scripts/sim2real/depth_box_perception.py`：修正 `calibrate_d435_from_ground_plane()` 中 `suggested_delta_pitch_rad` / `suggested_delta_roll_rad` 的符号（并确认与 `T_calib` 坐标系一致）。
4. [ ] 修改 `tests/test_depth_equivalence.py`：避免在 ARM64 FMA 1-ULP 精确边界 `0.055` 做零容差断言。
5. [ ] 重新生成 `fusion-g1-runner.tar.gz` 与 `.sha256` 并上传至 PC2 新目录校验。

### 阶段 2：PC2 现场基础调优（只读，不涉及运动）
1. [ ] 开启性能锁频：`sudo jetson_clocks`（并核实 `nvpmodel -q` 为 `MAXN`）。
2. [ ] 校准 PC2 系统时间（`sudo date -s "2026-12-15 HH:MM:SS"`）。
3. [ ] 调大 Linux UDP 缓冲：
   ```bash
   sudo sysctl -w net.core.rmem_max=26214400 net.core.wmem_max=26214400 net.core.rmem_default=8388608
   ```
4. [ ] 停止占用 `/dev/video4` 的 `videohub_pc4` 并重置 D435i，确认 Color 回到连续的 `/dev/video4 + /dev/video5`，双流时间戳域均为 `Global Time`。

### 阶段 3：激活 `~/fusion-venv` 完成 Step 2～4 回归验收（只读）
1. [ ] 运行 `bash run_real.sh check`：确认 `OFFLINE CHECK PASSED`，检查 `orin_summary.json` 中 `synthetic_depth_max_ms < 12`、`generator_dummy_max_ms < 80`、`loop_compute_p99_ms < 5`、`plan_max_abs_error_3_probes < 0.005`。
2. [ ] 原厂稳定站立 + 清空前方杂物，运行 `bash run_real.sh ground`：标定 D435i 外参倾角直至 `tilt_error_deg < 1.0°` 且 `|height_error_m| < 0.015 m`。
3. [ ] 摆放 `34 × 30 × 28 cm` 纸箱于 `(0.55, 0) m`（若贴近 RGB 下沿盲区则核对视野或微调至 `0.60–0.65 m`），按手册完成单箱 3 次、无箱、加杂物、双箱 `--pickup_xy` 的 `bash run_real.sh vision` 验收（位置误差 `< 2 cm`、角度误差 `< 3°`）。
4. [ ] （可选优化）将 `yoloe-11s-seg.onnx` 用本机 `trtexec --fp16` 编译为 `.engine`，将单帧选箱耗时从 `325 ms` 降至 `19 ms`。

### 阶段 4：进入 Step 7 实机运动前必查放行门槛
1. [ ] 确认末端手型（换回橡胶手或重新标定灵巧手 FK 偏置与负载）。
2. [ ] 核对本机固件底层控制协议（`MotionSwitcher ReleaseMode + rt/lowcmd` vs `API 7110 + rt/user_lowcmd`）。
3. [ ] 在 `sudo jetson_clocks` 下复测 50 Hz 控制循环 + 30 Hz 深度并发耗时，确保 `compute P99 < 5.0 ms`。
4. [ ] 确认吊具承重、独立急停流程与退出阻尼承接方案后再执行 Step 7 悬空测试。

---

## 五、对照飞书实机文档核查后的整改更新与现场必查记录表（2026-12-16）

对照本机 `G1edu-U2` 硬件台账与模式规范文档完成二次审计后，已完成以下源码与配置修复（全部离线单元测试与 Orin Python 3.8 AST 扫描已通过，待重新打包上传 PC2 实测验收）：

### 5.1 本轮代码与配置整改明细
1. **底层协议确认（原 ISS-08 解除）**：已证实本机 `G1edu-U2`（`mode_machine=5`，`mode_pr=0`）采用官方标准 `MotionSwitcher` + `rt/lowcmd` / `rt/lowstate`（`unitree_hg`）。
2. **`LowState` 完整性校验与遥控急停锁存（P0-3）**：
   - 在 `UnitreeG1LowLevelBridge` 的接收回调中监听 `wireless_remote`（`0x55 0x51`）`L2 + B`（`0x0220`）急停锁存纯阻尼，启动前有按键卡住则拒绝接管；
   - 在 50 Hz 消费路径新增 `LowState_` CRC32 校验（单包错拒收、连续 3 次锁存 `lowstate_crc_error`）、`tick` 严格递增判鲜、`mode_machine == 5`、`mode_pr == 0` 及 29 关节 `motorstate == 0` 故障位检查。
3. **悬空预备态安全交接与消除交接真空期（P0-2）**：
   - `activate_lowcmd()` 确认控制权后重新消费有效状态，过期或无新帧时拒绝主动接管；
   - `stand` / `stand-vision` / `carry` 默认启用 `PRE_GROUND_HOLD`（悬空调试态拉至 `default_joint_pos` 保持 → 人工下放双脚触地按 `Enter` 无缝切入 50 Hz 闭环，不消耗 `max_steps`，接地稳站后再启用 YOLOE 选箱与重置 LIO 世界原点）；支持终端按 `o` 键急停。
4. **D435i RGB 45 帧白平衡预热与选箱后纯 Depth 切流（P0-4）**：
   - 新增 `rgb_warmup_frames: 45`（消除开流前 10~45 帧青绿偏色），运动模式确认纸箱 3 帧后自动停掉 Color 流切为纯 Depth 单流，减轻 PC2 Orin 负载并杜绝运行中 Color 同步超时。
5. **退场阻尼强化与信号保护（P1-2）**：
   - 退场阻尼引入独立下限（下肢/腰 `kd ≥ 6.0`、手臂 `≥ 3.0`、手腕 `≥ 1.5`），不再随 `1_hanging` 的 `gain_scale=0.20` 衰减；默认 `damping_hold_sec` 提升至 **`1.00 s`**；
   - 注册 `SIGTERM` / `SIGHUP` 信号处理器确保 SSH 断线也能走完 1.0 s 阻尼与日志落盘；顺手修复了 `SafetyGuard.filter_command()` 首次调用时可能清除已锁存 `trigger_estop` 的隐患。
6. **PC2 机载运行隔离与 ROS 菜单兼容（P1-3 / P2-1）**：
   - `run_real.sh` 非 `localization` 分支自动清理 ROS 1 Noetic（菜单选 `2`）与 ROS 2 Foxy 全部污染环境变量，并自动启用 8 核 Orin NX CPU 亲和性隔离（控制绑核 `0-5`，定位绑核 `6-7`）；
   - `real_localization.py` 新增 Mid-360 静态点云地面倾角诊断（自动输出 `mid_mount_check.json`），检测到 ROS 1 Noetic 时给出清晰的 Foxy 菜单选 `1` 或 `fastlio_udp_bridge --ros_version ros1` 桥接提示。

### 5.2 现场实测必查记录表（P1-1 / P1-3 / P2-4）

| 必查项 | 对应阶段 | 实测检查方法与判据 | 实测记录（现场填写） |
| :--- | :---: | :--- | :--- |
| **末端手型与纸箱** | Step 7 前 | 确认已换装原厂 **170 g 被动橡胶手**（无灵巧手）；纸箱 **`34 × 30 × 28 cm` / `0.40 kg`** | `[ ] 已确认` |
| **Mid-360 目标 IP 切换与恢复** | Step 5 | 核对 `192.168.123.120` 目的 IP 从 PC1 (`.161`) 切至 PC2 (`.164`)；收工后确认是否改回 `.161` | 切前：`___` / 收工恢复：`___` |
| **Mid-360 倒装 `2.3°` 倾角方向** | Step 5 | 机器人平地近似直立时查看 `mid_mount_check.json`：`is_inverted=true`；**若 `measured_pitch_urdf_deg ≈ +2.3°` 且 `residual_tilt_vs_urdf_deg < 2.0°` 则与代码一致；若接近 `-2.3°` 且残差 `≈ 4.6°`，须先改 `kinematics_np.py` 符号再进 Step 10** | `pitch=___°` / `residual=___°` |
| **PC2 机载满载并发算力** | Step 5 后 | 开启 `sudo jetson_clocks` + 终端 B 实际运行 `FAST-LIO2` 建图状态下，终端 A 复跑 `bash run_real.sh check`：验证 `loop_compute_p99_ms < 5.0 ms`、`max_worker_ms < 80.0 ms`、`concurrent_depth_p99_ms < 12.0 ms` | `P99=___ms` / `worker=___ms` |
| **`g1-mode-console` 只读监看与退出** | Step 7–10 | 开只读面板 `127.0.0.1:8875`；运行中禁写；每次退场阻尼结束后等 **`≥ 2 s`** 且关节静止再执行 `exit_damp` | `[ ] 已遵守` |

### 第 7–9 步新增现场核验

- 先完成只读遥控按下与释放检查。复核失联时接收机的真实输出、独立防护和端到端急停延迟。
- 第 8、9 步计时结束后继续闭环，观察吊架重新承重时的控制表现。确认可靠承重且双脚仍接地后分别按 `y`、`Enter`。核对 `support_confirmed` 和 `support_wait_ticks`。
- 以上均需实机验收。第 10 步未增加等待阶段。

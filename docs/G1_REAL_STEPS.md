# Fusion G1 搬箱分级测试手册

适用 `sim2real` · G1 EDU U2 · 29 关节、原厂被动橡胶手、Orin NX、D435i、倒装 Mid-360

**首次到场建议先做到第 6 步。** 前六步不发送关节指令。第 7 至 10 步会接管实机，每次只运行一级。请逐段执行，核对结果再继续。

| 步骤 | PC2 命令 | 观察重点 |
|---|---|---|
| 1 | 两端核对文件 | 本版代码、模型和配置 |
| 2 | `bash run_real.sh check` | 板端离线检查 |
| 3 | `bash run_real.sh ground` | 空地标定检查 |
| 4 | `bash run_real.sh vision` | 实测箱心和朝向 |
| 5 | `bash run_real.sh localization` | B 终端保持定位运行 |
| 6 | `bash run_real.sh udp` | A 终端验收 100 包 |
| 7 | `bash run_real.sh hanging` | **实机** 悬空低增益保持 |
| 8 | `bash run_real.sh stand` | **实机** 落地静站 |
| 9 | `bash run_real.sh stand-vision` | **实机** 静站加视觉 |
| 10 | `bash run_real.sh carry 1.25 0 0.14` | **实机** 单次搬箱 |

> **现场保护**　本机（`G1edu-U2`，`mode_machine=5`，`mode_pr=0`）已确认走原厂标准 `MotionSwitcher` + `rt/lowcmd`（`unitree_hg` 命名空间）。上机前**确认已换装原厂 170 g 被动橡胶手**（本测试环境不装灵巧手）并备妥 **`34 × 30 × 28 cm` / `0.40 kg`** 轻纸箱。全程遵守龙门保护架悬挂上下电规范；建议另开只读 **`g1-mode-console`（`127.0.0.1:8875`）** 实时监看 `owner`、`FSM`、29 关节 `motorstate` 与遥控按键位（Fusion 运行期间禁止在网页端点击任何写入按钮）。所有实机动作命令须在 **`tmux`** 中运行，人员撤出运动及夹持范围。异常时**立即按物理遥控器 `L2 + B`（软件回调锁存，实际阻尼响应受传输和调度影响）**或终端 **`o` 键**；控制器也已捕获 `Ctrl+C`/`SIGTERM`/`SIGHUP`，退场时尝试发送 **1.0 秒足额纯阻尼**（下肢/腰 `kd ≥ 6.0`、手臂 `≥ 3.0`、手腕 `≥ 1.5`，悬空模式不衰减），程序不会自动恢复原厂控制。退出停发 `rt/lowcmd` 后至少等待 **≥ 2 秒**且确认关节静止，再通过 `g1-mode-console` `exit_damp` 或原厂流程恢复控制。不得徒手接机器人或箱子。
>
> 参考[宇树部署说明](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/deploy/deploy_real/README.md)和[官方 SDK](https://github.com/unitreerobotics/unitree_sdk2_python)。本程序无需手柄启停控制，但始终实时监听遥控器 `L2 + B` 急停信号。

## 1　Windows 发包，Orin 校验

使用随附的 `fusion-g1-runner.tar.gz` 和同名 `.sha256` 文件。单独拉 Git 分支不包含模型和深度样本。使用新目录，避免覆盖旧部署。首次连接核验 SSH 主机指纹。

**Windows PowerShell**　在两个文件所在目录运行，输入核实过的 PC2 用户名和主机地址。

```powershell
$pkg = 'fusion-g1-runner.tar.gz'
$want = ((Get-Content -LiteralPath "$pkg.sha256" -Raw) -split '\s+')[0]
if ((Get-FileHash -LiteralPath $pkg -Algorithm SHA256).Hash -ne $want) {
    throw 'SHA256 mismatch'
}
$pc2 = Read-Host 'PC2 user@host'
$remote = ssh $pc2 'mktemp -d "$HOME/fusion-run.XXXXXX"'
if ($LASTEXITCODE -or $remote -notmatch '^/[A-Za-z0-9_./-]+$') { throw 'SSH failed' }
scp $pkg "$pkg.sha256" ($pc2 + ':' + $remote + '/')
if ($LASTEXITCODE) { throw 'Upload failed' }
Write-Output "cd '$remote'"
ssh $pc2
```

**PC2 终端 A，Linux Bash（建议先进入 `tmux new -s fusion_ctrl`）**　若登录时 `~/.bashrc` 弹出 `ros:foxy(1) noetic(2) ?` 菜单，**按平时习惯选 `2`（Noetic）即可**——`run_real.sh` 执行除 `localization` 外的所有命令时，会自动清空全部 ROS 1 Noetic / ROS 2 Foxy 环境变量（`PYTHONPATH`、`LD_LIBRARY_PATH` 中的 `/opt/ros/*`、`ROS_DISTRO` 等）并开启 `PYTHONNOUSERSITE=1`，同时在 8 核 Orin NX 上自动把控制进程绑在 CPU 核 `0-5`（核 `6-7` 留给终端 B 定位链），全部算法均在 PC2 机载运行。先粘贴上一段输出的 `cd` 命令校验解包：

```bash
sha256sum -c fusion-g1-runner.tar.gz.sha256 &&
  tar -xzf fusion-g1-runner.tar.gz &&
  cd fusion-g1-runner &&
  sha256sum -c SHA256SUMS && cat REVISION.txt && pwd
```

应全部为 `OK`。记下 `pwd` 的绝对路径。以后两个终端都从该目录运行。重新 SSH 登录后重新进入该目录并设置环境变量。

## 2　A 终端环境调优与板端预检

**PC2 现场基础调优（建议每次开机后先执行）**　全部感知、规划与控制均在 PC2（Orin NX）本地运行。为保证 50 Hz 控制、30 Hz 深度、2.5 Hz Generator 与 10 Hz FAST-LIO2 并发实时性，先执行锁频、校时与内核 UDP 缓冲调优；若后台服务（如 `videohub_pc4`）占用了 `/dev/video4` 导致 D435i 彩色流退化为 `system_time`，请在 Unitree Explore App 关闭头部视频服务后重插/复位 D435i。

```bash
sudo jetson_clocks
sudo sysctl -w net.core.rmem_max=26214400 net.core.wmem_max=26214400 net.core.rmem_default=8388608
# 若 date 显示年份滞后（如 2023 年），先按当前真实时间校时：
# sudo date -s "2026-12-15 HH:MM:SS"
```

**单独编译 TensorRT 8.5 FP16 引擎（可选）**　也可直接跳至下方 `bash run_real.sh check` 自动触发编译。观测编码器采用 opset 16 展开 LayerNorm；去噪器采用动态最大值预缩放 RMSNorm，彻底消除 FP16 平方溢出（`> 256²`），同时保留 Tensor Core FP16 推理速度以满足 `< 80 ms` 预算；脚本还会自动编译 `yoloe-11s-seg_trt85_fp16.engine`（将选箱单帧耗时从 CPU ~325 ms 降至 ~19 ms）。文件名均使用 `*_trt85_fp16.engine`，切勿将历史未缩放的旧引擎改名混用。

```bash
models=sim2real/exports/v6.0_onboard
bash "$models/build_trt85_engines.sh" &&
  test -s "$models/generator_obs_encoder_trt85_fp16.engine" &&
  test -s "$models/generator_denoiser_step_trt85_fp16.engine" &&
  echo 'Generator & YOLOE FP16 build OK'
```

看到 `build OK` 后仍需完成下方完整预检。若编译中断，请在新目录重新解包并编译。不要复制其他机器的引擎或历史通过记录。

**完整预检**　在 A 终端激活独立 Python 3.8 环境（如 `source ~/fusion-venv/bin/activate`，**不加载 ROS 工作空间**），进入解包目录执行。

```bash
bash run_real.sh
uname -m
python3 -V
ip -br addr
read -r -p 'Verified G1 network interface: ' G1_IFACE
export G1_IFACE
ip link show dev "$G1_IFACE"
```

只输入真实机器人状态网卡名。控制侧使用 DDS 域 0。确认 Linux aarch64、Python 3.8+、TensorRT 8.5.x，以及 NumPy、SciPy、PyYAML、OpenCV、ONNX Runtime、PyCUDA、pyrealsense2 和 unitree_sdk2py 均在控制环境可用。

```bash
bash run_real.sh check
```

若两份 Generator 引擎都不存在，预检会在本机用 trtexec 构建。脚本检查文件、依赖、YOLOE 模型、离线测试、模拟深度、200 步模拟自主控制和 200 步悬空指令。若 trtexec 不在默认位置，在当前终端将 `TRTEXEC` 设为其绝对路径。

**继续条件**　退出码为 0 且最后出现 `OFFLINE CHECK PASSED`。在 `Logs` 输出的目录查看 `orin_summary.json` 与 `summary.json`。设备、模型、配置或控制代码变更后重新检查，不能复制其他板的通过记录。

| 项目 | 沿用的项目判据 |
|---|---|
| 推理 | Tracker P99 < 3.5 ms，Generator 工作线程最大值 < 80 ms |
| 一致性 | 三组同噪声输出最大绝对差 < 0.005 |
| 深度、并发主循环 | 40 帧深度全部有效且最大值 < 12 ms；**50 Hz 控制 + 30 Hz 深度 + 2.5 Hz 规划三线程并发下**深度 P99 < 12 ms、控制计算 P99 < 5 ms |
| 自主模拟 | 200 步，至少两次规划交付，进入视觉跟踪且无故障 |
| 悬空模拟 | 进入 `HANGING_HOLD`，默认目标保持稳定，交接跳变 `handoff_max_deg <= 25°` |

查看 `orin_summary.json`。确认 `synthetic_depth_invalid_indices` 为空数组，`synthetic_depth_frames` 为 40，`synthetic_depth_max_ms` 小于 12。这项计时覆盖模拟深度帧的几何处理。现场图像传输、YOLOE 首次选箱和控制器读到结果前的等待还需单独验证。更新本版后重新运行预检。

可单独用 `bash run_real.sh dry-hanging` 复查悬空指令。旧版在悬空软启动结束后启用落地 Tracker，离线发现左髋目标跳变 16.59°。本版悬空保持默认姿态，原条件复测为 0°，实际响应仍待测。Windows CPU 功能测试不能替代板端计时。未通过时暂停实机动作，保留日志，仍可独立做只读排查。

## 3　A 终端检查地面

原厂控制下在**平整硬质地面**（避开软泡沫地垫厚度压缩干扰）稳定站立，脚底接触地面。前方保持空地，关闭占用 D435i 的程序。悬吊时不做此检查。

```bash
bash run_real.sh ground
```

核对 `valid=true`、`tilt_error_deg < 1.0`、高度差绝对值 `< 0.015 m`（同时参考消除倾角杠杆效应后的 `tilt_corrected_height_error_m` 与只读探测到的 `motion_switcher_mode`）。若相机支架存在固定安装角偏差，输出的 `recommended_calib_delta_rpy_deg` 已按 47.6° 安装俯角求出精确闭式修正值（单位：度）。可在确认空旷硬地站稳后执行：

```bash
bash run_real.sh ground --write_local_calib
bash run_real.sh ground
bash run_real.sh check
```

第一条命令将标定值写入 `sim2real/configs/local_calib_override.yaml`（不修改包内主 YAML，保持 `SHA256SUMS` 完整）；第二条复测确认 `tilt_error_deg < 1.0°`；第三条刷新绑定该单机标定文件的 `orin_pass.json` 指纹。

## 4　A 终端只读识别箱子

初试用 34 × 30 × 28 cm、0.40 kg 的轻箱，平放，长边朝前。以初始躯干垂直投影为原点，X 向前、Y 向左。在 `(0.55, 0) m`（注：D435i 彩色流对齐深度图后地面可见近界约 `X ≈ 0.52 m`，若 `(0.55, 0) m` 处纸箱近边贴近 RGB 下沿盲区，可移至 `(0.60, 0) m`～`(0.65, 0) m`，后续步骤统一使用同一 `--pickup_xy`）摆一只箱子，人员撤离后执行。

```bash
bash run_real.sh vision
```

1. 独立执行三次，检查 `center_m` 与尺量箱心。Z 为离地高度，约 0.14 m。长边角度 `long_axis_deg` 按 180° 等价。项目目标为位置误差 < 2 cm、角误差 < 3°。
2. 两侧加入不遮挡纸箱且不侵入手脚区域的普通杂物，重复并记录结果。取走纸箱时机器应拒绝确认。无箱测试报错符合预期。
3. 双箱先限于只读测试。两只合格箱子都被识别且未指定取箱区域时应拒绝。确认指定箱子时用下面的命令。

```bash
bash run_real.sh vision --pickup_xy 0.55 0
```

取箱区域半径 0.10 m。代码已自动跳过开流前 **45 帧（约 1.5 s）RGB 白平衡/自动曝光预热帧**（消除 D435i 开机青绿偏色）；YOLOE 按 `shipping box` 提取轮廓，通过几何检查并确认三帧后切回深度跟踪（运动模式下确认后自动关闭 Color 流切换为纯 Depth 单流，消除运行期 RGB 同步超时并降低 Orin 负载）。紧贴双箱可能合并，纯色方块可能漏检。错误接受、明显抖动或 90° 跳变时停止升级。识别功能不提供路径避障。

## 5　B 终端启动定位与现场必查核对，保持前台运行

新开同一 PC2 的 SSH 终端 B（建议 `tmux new -s fusion_lio`），进入第 1 步的目录。

> **关于 `ros:foxy(1) noetic(2) ?` 菜单**：
> - 若使用 PC2 已离线编译的 ROS 2 Foxy 定位包（`~/fusion_ros2_ws`，`livox_ros_driver2 v1.2.4 + fast_lio`），**终端 B 登录时选 `1`（Foxy）**，然后按下方命令运行 `bash run_real.sh localization`（自动设 `ROS_DOMAIN_ID=42` 并绑核 `6-7`）。
> - 若终端 B 选 **`2`（ROS 1 Noetic）** 并自行启动 Noetic 版 `livox_ros_driver2` 与 `fast_lio`，请直接运行 `python3 -m scripts.sim2real.fastlio_udp_bridge --ros_version ros1 --odom_frame imu` 接入第 6 步 `bash run_real.sh udp`（`run_real.sh localization` 检测到 Noetic 会给出该提示并阻止混叠）。

**第 5 步现场必查清单（必须记录结果后再进入第 10 步 `carry`）**：
1. **Mid-360 目标 IP 核对与切换记录**：核对雷达（`192.168.123.120`）的 `pointcloud_destination` / `imu_destination` 是否已从 PC1（`192.168.123.161:56301/56401`）切换至 **PC2（`192.168.123.164`）**；切换前确认不影响 PC1 必需服务，并记录测试收工后是否需改回 PC1。
2. **Mid-360 倒装 `2.3°` 倾角方向实测核对**：让机器人在平地上近似直立，查看 `bash run_real.sh localization` 打印的 `Raw cloud:` 以及该次日志目录下的 `mid_mount_check.json`：
   - 确认 `is_inverted = true`（`dominant_ground_z_m ≈ +1.15 ~ +1.35 m`）；
   - 核对 **`measured_pitch_urdf_deg`** 与 **`residual_tilt_vs_urdf_deg`**：若 `measured_pitch_urdf_deg ≈ +2.3°` 且 `residual_tilt_vs_urdf_deg < 2.0°`，说明实机倾角与代码 `Ry(+2.3°) @ Rx(π)` 一致；若实测接近 **`-2.3°`** 且残差 **`≈ 4.6°`**（终端会打印 `[WARN]`），请**暂停第 10 步**并先修正 `kinematics_np.py` 中 `T_TORSO_MID360_RAW_INVERTED` 的俯仰符号！
3. **满载叠加并发算力复测（进入第 10 步前必做）**：保持终端 B `FAST-LIO2` 实际运行建图状态，在终端 A 复跑一次 `bash run_real.sh check`，确认在 `sudo jetson_clocks` + CPU 亲和性隔离（核 `0-5` / `6-7`）+ `FAST-LIO2` 真实负载下，仍满足 `loop_compute_p99_ms < 5.0 ms`、`max_worker_ms < 80.0 ms`、`concurrent_depth_p99_ms < 12.0 ms`。

```bash
source /opt/ros/foxy/setup.bash
read -r -p 'ROS workspace install/setup.bash: ' ROS_SETUP
source "$ROS_SETUP"
export ROS_DOMAIN_ID=42
ros2 pkg prefix livox_ros_driver2
ros2 launch fast_lio mapping.launch.py --show-args
```

确认实际 launch 支持 `config_path`、`config_file` 和 `rviz`。参考 [Livox 驱动](https://github.com/Livox-SDK/livox_ros_driver2/blob/master/launch_ROS2/msg_MID360_launch.py)和 [FAST-LIO 启动文件](https://github.com/hku-mars/FAST_LIO/blob/ROS2/launch/mapping.launch.py)。

对照现场发布代码和 TF 判断 `/Odometry` 的原点。若上游给 IMU 原点且外参符合包内约定，输入 `imu`。若已给雷达原点，输入 `lidar`。不确定就暂停核对，避免重复补偿。

```bash
read -r -p 'Verified odometry origin (imu/lidar): ' ODOM_FRAME
export ODOM_FRAME
bash run_real.sh localization
```

命令在 ROS 域 42 检查重复发布者和 UDP 端口，启动 Livox、检查原始点云倒装与 IMU、启动 FAST-LIO 和 UDP 桥。看到 `Keep this terminal running` 后，**保留 B，回到 A**。失败查看 B 的 `livox.log`、`mapping.log` 和 `bridge.log`。

## 6　A 终端验证定位

```bash
bash run_real.sh udp
```

接收 100 个本机 UDP 包，约 10 Hz，源时间严格递增，最大接收及源时间间隔均小于 0.50 s。检查完成后释放端口 28510。记录静态首尾位移，核对时钟同步和基准点。静态收包不能替代动态验收。按现场规程完成原厂控制下的回环验证，项目目标为返回同一点后的水平漂移 < 3 cm。

**首次到场建议停在这里。** 核实动态感知、双掌 FK、关节映射、吊装方案、独立急停和退出支撑。后续每次测试单独放行。若本次收工，确认没有运行搬箱控制后在 B 按 Ctrl+C。

## 第 7 步前　实机放行与安全交接规范

以下命令仅在 **PC2 终端 A（`tmux` 会话内）** 逐条运行。每次动作前由操作员和监护人共同确认以下事项。

- **末端手型与纸箱核对**：实机运动前必须确认已**换装原厂 170 g 被动橡胶手**（本测试环境无灵巧手，与双掌 FK 偏置 `[0.1054, 0.0, 0.0962] m` 一致），纸箱为 **`34 × 30 × 28 cm` / `0.40 kg`**。
- **底层状态校验与急停就绪**：控制器已自动启用 50 Hz `LowState_` **CRC32 校验、`tick` 递增判鲜、`mode_machine == 5`、`mode_pr == 0`、29 关节 `motorstate == 0`**，并在收到有效按键帧时锁存 **遥控器 `L2 + B`**（启动前若遥控器有按键卡住将自动拒绝接管）。同时支持终端按 **`o` 键**软急停；所有故障、急停、`Ctrl+C`、`SIGTERM`/`SIGHUP` 或正常结束均尝试 **1.0 秒纯阻尼保持**（下肢/腰 `kd ≥ 6.0`、手臂 `≥ 3.0`、手腕 `≥ 1.5`）。
- **标准悬空交接流程（严禁在落地站立态 `FSM 500/501` 直接调 `--release_motion_switcher`！）**：
  1. 机器人挂在龙门保护架上（双脚离地 `5–15 cm`），由物理遥控器 `L2+B`（阻尼）→ `L2+R2`（或 `g1-mode-console` `debug`）切入**黄灯调试态（`owner == ""`）**；
  2. 在终端 A 执行 `bash run_real.sh hanging` / `stand` / `stand-vision` / `carry ...`（默认不传 `--release_motion_switcher`）；
  3. 对 `stand` / `stand-vision` / `carry`，程序先在**悬空预备态**以 `2.5 s` 余弦平滑拉到 `default_joint_pos` 并稳定保持（期间 `stand-vision`/`carry` 后台同步完成 D435i 45 帧 RGB 白平衡预热，不消耗 `max_steps` 计数）；
  4. 终端打印 `[G1 Onboard] 悬空预备就绪` 后，缓慢下放吊绳使双脚稳固触地（保持龙门防坠，人员撤出运动范围，禁止徒手扶接），按 **`Enter`（或 `]`）** → 保持 250 Hz `LowCmd` 发送线程运行，切入 50 Hz 闭环稳站（`2.5 s` `STARTUP_RAMP` 期间自动完成接地后 YOLOE 3 帧选箱、切纯 Depth 单流与落地 LIO 世界原点标定）；
  5. 仅当在极特殊已落地工况且现场负责人明确授权时，才使用 `--no_wait_ground` / `--release_motion_switcher`（绝不把它们作为报错后的默认重试）。
- **只读监看与退场恢复（`g1-mode-console` 共存规范）**：可并行保持只读 `g1-mode-console`（`127.0.0.1:8875`）监看状态；Fusion 运行中禁止在网页端触发任何写入操作；每次运行结束并由龙门架可靠承重后，**至少等待 `≥ 2 秒` 且确认关节静止**，再通过 `g1-mode-console` 执行 `exit_damp` 或按原厂流程恢复主运控。
- **唯一控制源与手输确认**：确认现场只有一个运动控制源；按提示核对阶段、网卡与目标后手输 `START <阶段名>`，按回车取消。

**每级共同通过条件**　进程正常结束，`summary.json` 中 `passed=true`、`fault_reason` 为空、`write_failures=0`、`damping_writes>0`。最后一项只能证明本地写入被接受。还需核对现场动作、日志周期及退出状态。无日志、进程中断、动作异常或人员无法判断均暂停，不能直接重试下一级。

### 只读遥控核验

在 PC2 终端 A（Linux Bash）运行 `bash run_real.sh remote`。沿用核实过的 `G1_IFACE`，程序只订阅 LowState，不发布 LowCmd。吊架可靠承重，遥控按键全部松开。按现场已核实不会触发动作或模式切换的按键，再松开。15 秒内应看到对应按键掩码和 `passed=true`。无已核实的安全按键、掩码不符或检查失败时暂停。

每次接管都要求有效空闲遥控帧。控制权查询后须重新取得通过校验的状态，40 ms 内无新有效帧则拒绝主动指令。运行中遥控数据全零、头部错误或有效状态过期会锁存阻尼。接收机若持续转发格式有效的旧按键值，软件无法仅凭帧头识别无线失联。只读检查不能证明独立急停有效，现场仍需单独核验防护。

## 7　悬空检查，约 6 秒

足部完全离地 `5–15 cm`，四肢有活动空间，不摆箱子。先经 `L2+B` → `L2+R2`（或 `g1-mode-console` `debug`）切至黄灯调试态（`owner == ""`）。

```bash
bash run_real.sh hanging
```

- 现场确认词为 `START hanging`。以 20% 标称主动增益，在约 2.5 秒内过渡到默认姿态，之后保持（共 300 个控制周期）。结束时执行 **1.0 秒全额安全阻尼**（`kd ≥ 6.0 / 3.0 / 1.5`，不随 20% 缩放）。
- 观察左右关节方向、抖动和软启动末端。确认无突跳、异常声响、牵拉和左右反向。核对 `handoff_max_deg` 与离线基线，结合 `q_sdk` 看实际关节响应。
- 结束后保持吊装，复核日志。悬空模式不会主动平衡，**禁止运行中直接落地**。

## 8　落地静站，约 10 秒后等待支撑确认

机器人先在龙门架上保持**悬空调试态（`owner == ""`）**，清走箱子和周围杂物，防坠持续有效。

```bash
bash run_real.sh stand
```

现场确认词为 `START stand`。程序先在悬空预备态用 `2.5 s` 拉至默认站姿并保持；待终端提示就绪后，缓慢下放吊绳使双脚稳固触地（微松吊绳），按 **`Enter`** 无缝切入 50 Hz 闭环站立（落地后共执行 500 个周期，约 10 秒）。运行中可随时按遥控器 **`L2 + B`** 或终端 **`o`** 键触发 1.0 秒阻尼退场。观察落脚切入瞬间、2.5 秒稳站以及退出时刻：持续倾倒、脚底打滑、连续意外迈步、抖动或吊具承担主要重量时，均不能通过。

**第 8、9 步正常退场**　500 周期结束后显示 `WAIT_SUPPORT`，继续闭环平衡，不会按时自动撤销支撑。监护人确认龙门架已可靠承重且双脚仍接地后，操作员单独按小写 `y`，稍停再按 `Enter`。不要粘贴、提前输入或在平衡中把双脚吊离地面。程序无法检测吊架承重。严禁无人值守。故障、急停或中断可直接进入阻尼，须全程防坠。日志须有 `support_confirmed=true` 和 `support_wait_ticks>0`。

## 9　静站加视觉，约 10 秒后等待支撑确认

先按第 4 步单箱布置（`34 × 30 × 28 cm` / `0.40 kg` 纸箱）并复测 `vision`；随后挂回龙门架进入**悬空调试态（`owner == ""`）**，确保箱子位于落地后的正前方取箱区。

```bash
bash run_real.sh stand-vision --pickup_xy 0.55 0
```

现场确认词为 `START stand-vision`。悬空预备态完成 2.5 s 默认站姿拉起（同时后台自动消化完 45 帧 D435i 白平衡预热）；下放吊绳双脚触地后按 **`Enter`** 无缝进入 50 Hz 闭环稳站（落地后 2.5 s 内自动完成 YOLOE 3 帧纸箱确认并切换为纯 Depth 单流，共 500 个周期，不启动搬箱规划）。观察机器人有没有因视觉线程失稳，核对无 `initial_box_unconfirmed`、`vision_timeout`、`camera_timeout` 且控制周期达标。如已调整箱位，`vision`、`stand-vision`、`carry` 三次均使用同一组实测取箱坐标。

**退场按第 8 步执行**，等待 `WAIT_SUPPORT` 后核实承重，分两次按 `y` 和 `Enter`。

## 10　单箱短距离搬运，最多约 30 秒的控制循环

**注意**　搬箱仍按原有时限退场，没有静站的承重确认等待。未验证持箱、超时和故障退场防护前不要执行。

先使用空旷场地。确认 B 终端仍在正常运行且已完成第 5 步的三项现场核对（Mid-360 目的 IP、倒装 `2.3°` 倾角方向、满载并发 `check`）。若已关停，先重复第 5、6 步。将机器人挂于龙门架进入**悬空调试态（`owner == ""`）**，确认箱子摆放在落地正前方对应 `--pickup_xy` 位置，检查手掌空间、整条路线、目标区域和随动防坠。除 `0.40 kg` 轻箱外，通道内不摆杂物。按实际任务事先记录可接受的放置误差。

| 参数 | 本例含义 |
|---|---|
| `--pickup_xy 0.55 0` | 落地后躯干前方 0.55 m，正中取箱（若贴近 RGB 下沿盲区，可统一改用 `0.60 0`） |
| `carry 1.25 0 0.14` | 最终箱心在落地稳站后建立的坐标系前方 1.25 m、横向 0 m、离地 0.14 m |
| 预计箱心位移 | 1.25 − 0.55 = 0.70 m。每次落地稳站完成时自动重建世界原点 |

```bash
bash run_real.sh carry 1.25 0 0.14 --pickup_xy 0.55 0
```

1. 程序先收 100 个定位包。核对目标坐标、网卡、UDP 结果、现场状态后，手输 `START carry`。
2. 悬空预备态用 `2.5 s` 拉至默认站姿并完成 D435i 45 帧预热；缓慢下放吊绳使双脚稳固触地后按 **`Enter`** 无缝切入 50 Hz 闭环稳站；落地稳站 `2.5 s` 内程序自动用真实接地姿态完成 YOLOE 3 帧选箱、切纯 Depth 单流、并以落地稳态重置 `FAST-LIO2` 世界原点，确认通过后自动启动搬箱规划。
3. 监护人观察接近、下蹲、双掌接触、抬离地面、移动、放稳和退出。若首次抬起又提前着地，出现大幅调整、拖箱、夹偏或偏离通道，**立即按物理遥控器 `L2 + B` 或终端 `o` 键急停**。不要靠近扶箱。记录发生时刻并保留日志。
4. 等控制器完成 1.0 秒阻尼并完全退出、设备已被可靠支撑、且**等待 `≥ 2 秒`**后通过 `g1-mode-console` `exit_damp` 恢复安全状态，再测最终箱心的 X、Y 和朝向。`task_latched=true` 仅为内部完成标记（当前水平锁存阈值为 **0.55 m**），实测误差须满足事先约定的容差。
5. 单箱先重复验收，再只在通道外逐次增加不遮挡箱子的干扰物。搬箱程序退出后才在 B 终端按 Ctrl+C 停止定位链，并按记录决定是否恢复 Mid-360 目标 IP 至 PC1。

## 11　保存结果与排查

每次命令开头打印 `Logs` 和唯一路径。`args.json` 记录参数，成功的检查写 `summary.json`。动作产生控制帧后保存 `run.npz`。预检失败可能只有参数文件和终端报错。定位日志目录还含 `mid_raw.npy` 和生成的配置，注意现场数据保密。

**PC2 终端 A**　以下两段只读回日志或打包，不触发动作。

```bash
read -r -p 'Full path of run.npz: ' RUN
bash run_real.sh report "$RUN"
```

```bash
archive="../fusion-tests-$(date +%Y%m%d-%H%M%S).tar.gz"
tar -czf "$archive" REVISION.txt sim2real/logs/real &&
  realpath "$archive"
```

**Windows PowerShell**　在本机单独的记录目录保存上一段打印的压缩包。

```powershell
$pc2 = Read-Host 'PC2 user@host'
$logPath = Read-Host 'Absolute archive path'
scp ($pc2 + ':' + $logPath) .
if ($LASTEXITCODE) { throw 'Download failed' }
```

| 现象 | 停止后先检查 |
|---|---|
| `check` 未通过或指纹变化 | 查输出和 `orin_summary.json`，核对同一板端、模型版本、引擎、供电模式、温度和占用。不复制通过记录或放宽阈值 |
| 相机超时、无法唯一确认、误选箱 | 查 USB 占用、安装、空地标定、尺寸、光照和区域。回第 3、4 步 |
| `lio_timeout`、UDP 间隔异常 | 查 B 的三个日志、里程计原点与时间、ROS 域和重复发布者。回第 5、6 步 |
| `LowState` 过期、`command_watchdog`、写失败 | 核对网卡、DDS、板端负载和控制权，完成只读验证后从悬空重新验收 |
| `planner_timeout` | 对照 `max_worker_ms`、`compute_p99_ms` 与板端预检，核查引擎和并发负载 |
| `box_released_off_target` 或 `task_incomplete` | 保存视频和 `run.npz`，核对首次离地、再触地、双掌位置、箱体尺寸与落点，不自动重抓 |

**每轮记录**　日期、版本、测试级别、现场负责人、箱体及重量、起点、目标、实测箱心与角度、误差、是否再触地、是否由吊具承重、故障、日志路径、是否允许下一步。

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

> **现场保护**　核对本机固件、手型、运动服务、原厂操作规程和独立停机方法。受训监护人负责急停与防坠，检查吊具、承载、跌落区、摆动净空和退出支撑。人员撤出运动及夹持范围。异常时立即按现场已演练的独立停机流程处理，不能依靠 SSH 或 Ctrl+C 急停。退出时程序尝试约 0.5 秒阻尼，机器人可能失去支撑，程序不会自动恢复原厂控制。不得徒手接机器人或箱子。
>
> 参考[宇树部署说明](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/deploy/deploy_real/README.md)和[官方 SDK](https://github.com/unitreerobotics/unitree_sdk2_python)。Fusion 未实现原厂示例的同款遥控器启停流程。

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

**PC2 终端 A，Linux Bash**　先粘贴上一段输出的 `cd` 命令。A 使用已有的 JetPack 控制环境，不加载 ROS 工作空间。

```bash
sha256sum -c fusion-g1-runner.tar.gz.sha256 &&
  tar -xzf fusion-g1-runner.tar.gz &&
  cd fusion-g1-runner &&
  sha256sum -c SHA256SUMS && cat REVISION.txt && pwd
```

应全部为 `OK`。记下 `pwd` 的绝对路径。以后两个终端都从该目录运行。重新 SSH 登录后重新进入该目录并设置环境变量。

## 2　A 终端环境调优与板端预检

**PC2 现场基础调优（建议每次开机后先执行）**　为保证 50 Hz 控制与 30 Hz 深度并发实时性、UDP 收包完整性及日志时间戳准确，先在 PC2 执行锁频、校时与内核 UDP 缓冲调优；若后台服务（如 `videohub_pc4`）占用了 `/dev/video4` 导致 D435i 彩色流退化为 `system_time`，需按现场规程释放占用并重插/复位 D435i。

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

取箱区域半径 0.10 m。YOLOE 按 `shipping box` 提取轮廓，通过几何检查并确认三帧后切回深度跟踪。紧贴双箱可能合并，纯色方块可能漏检。错误接受、明显抖动或 90° 跳变时停止升级。识别功能不提供路径避障。

## 5　B 终端启动定位，保持前台运行

新开同一 PC2 的 SSH 终端 B，进入第 1 步的目录。先核对倒装、雷达 IP（`192.168.123.120`）、**雷达点云与 IMU 发送目标 IP（须指向 PC2 `192.168.123.164` 而非 PC1 `.161`；切换前请现场确认不影响 PC1 必需服务）**、接收网卡、外参和 ROS 包版本。需已安装 ROS 2 Foxy、`livox_ros_driver2` 和 `fast_lio`（如 PC2 已编译的 `~/fusion_ros2_ws/install/setup.bash`）。现场已有整套服务时勿重复启动，确认来源后做第 6 步。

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

## 第 7 步前　实机放行与交接

以下命令仅在 **PC2 终端 A** 逐条运行。每次动作前由操作员和监护人共同确认以下事项。

- **末端手型与净空核对**：实机运动前必须确认已**装配原厂 170 g 被动橡胶手**（与策略训练质量及双掌 FK 偏置 `[0.1054, 0.0, 0.0962] m` 一致，禁止携带未标定的重型灵巧手直接执行抓取搬运）。落地静站 `2.5 s` 软启动期间双臂会向前下摆约 `30°`、髋部微蹲，交接前必须确保前方净空。
- **底层控制通道核对**：程序采用官方标准 `MotionSwitcher` + `rt/lowcmd`（已先完成发布器初始化再释放控制权，消除交接空档）。首次在 **第 7 步悬空吊起（20% 低增益）** 下实测确认本机固件响应 `rt/lowcmd` 指令。
- 上一级测试记录已复核。确认当前姿态、独立防坠、退出支撑和现场停机措施适用于这一级。每次运行都会结束并尝试阻尼，结束前就要做好承接准备。
- 确认现场只有一个运动控制源，另一终端不得另起控制脚本。按本机固件对应的原厂流程核对运动控制权和起始姿态。不要在无支撑时释放原厂运动服务。
- 看到终端打印的阶段、网卡、目标和控制权提示后逐项核对，按提示手输确认词。按回车取消。脚本只校验本机预检记录，前级动作和现场保护由人确认。
- 默认只允许原厂运动服务已空闲时接管。若出现 `Native motion controller not released`，暂停并核对交接流程。仅在设备已被独立支撑且现场规程明确要求由本程序释放时，才在这一次命令末尾加 `--release_motion_switcher`。此时确认词变为 `RELEASE 阶段名`，会实际请求释放控制权。不得把该选项当作报错后的默认重试。
- 每次结束先确认设备已被可靠承接，再按厂商流程核实并恢复控制状态。切换姿态、布置箱子和重新接近设备均须在现场负责人确认安全后进行。

**每级共同通过条件**　进程正常结束，`summary.json` 中 `passed=true`、`fault_reason` 为空、`write_failures=0`、`damping_writes>0`。最后一项只能证明本地写入被接受。还需核对现场动作、日志周期及退出状态。无日志、进程中断、动作异常或人员无法判断均暂停，不能直接重试下一级。

## 7　悬空检查，约 6 秒

足部完全离地，四肢有活动空间，不摆箱子。核对安装和姿态符合本机悬吊规程。

```bash
bash run_real.sh hanging
```

- 现场确认词为 `START hanging`。以 20% 标称增益，在约 2.5 秒内过渡到默认姿态，之后保持。共 300 个控制周期。
- 观察左右关节方向、抖动和软启动末端。确认无突跳、异常声响、牵拉和左右反向。核对 `handoff_max_deg` 与离线基线，结合 `q_sdk` 看实际关节响应。切换量是指令差，不能代表实机跟踪误差。
- 结束后保持吊装，复核日志。悬空模式不会主动平衡，**禁止运行中直接落地**。

## 8　落地静站，约 10 秒

按独立流程恢复并建立可交接的双脚稳定站姿，防坠持续有效。清走箱子和周围杂物。

```bash
bash run_real.sh stand
```

现场确认词为 `START stand`。共 500 个周期。观察交接瞬间、2.5 秒软启动末端以及退出时刻。持续倾倒、脚底打滑、连续意外迈步、抖动或吊具承担机器人主要重量时，均不能通过。此级只运行站立控制。

## 9　静站加视觉，约 10 秒

重新按第 4 步单箱布置并复测 `vision`。核对箱心、朝向和取箱区域后再继续。

```bash
bash run_real.sh stand-vision --pickup_xy 0.55 0
```

现场确认词为 `START stand-vision`。启动前必须确认到指定区域的纸箱。共 500 个周期，不启动搬箱规划。观察机器人有没有因打开相机而失稳。核对 `vision_timeout`、`camera_timeout` 和控制周期，箱子在视野内时持续丢失不可放行。如已调整箱位，`vision`、`stand-vision`、`carry` 三次均使用同一组实测取箱坐标。

## 10　单箱短距离搬运，最多约 30 秒的控制循环

先使用空旷场地。确认 B 仍在正常运行。若已关停，先重复第 5、6 步。重新检查起始朝向、地面标记、相机可见性、手掌空间、整条路线、目标区域和随动防坠。除轻箱外，通道内不摆杂物。按实际任务事先记录可接受的放置误差。

| 参数 | 本例含义 |
|---|---|
| `--pickup_xy 0.55 0` | 启动时躯干前方 0.55 m，正中取箱 |
| `carry 1.25 0 0.14` | 最终箱心在起始坐标系前方 1.25 m、横向 0 m、离地 0.14 m |
| 预计箱心位移 | 1.25 − 0.55 = 0.70 m。每次重新启动都重建原点 |

```bash
bash run_real.sh carry 1.25 0 0.14 --pickup_xy 0.55 0
```

1. 程序先收 100 个定位包。核对目标坐标、网卡、UDP 结果、现场状态后，手输 `START carry`。控制器还会在交接前检查箱子、定位和机器人状态。
2. 监护人观察接近、下蹲、双掌接触、抬离地面、移动、放稳和退出。若首次抬起又提前着地，出现大幅调整、拖箱、夹偏或偏离通道，执行现场停机流程。不要靠近扶箱。记录发生时刻并保留日志。
3. 等控制器完全退出、设备已被可靠支撑并恢复安全状态，再测最终箱心的 X、Y 和朝向。`task_latched=true` 仅为内部完成标记。当前配置的水平锁存阈值为 **0.55 m**，不能据此认定厘米级放置成功。实测误差须满足事先约定的容差。
4. 单箱先重复验收，再只在通道外逐次增加不遮挡箱子的干扰物。每次换场先回第 4 步。首次搬运不试多箱。搬箱程序退出后才在 B 终端按 Ctrl+C 停止本次启动的定位链。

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

# Fusion G1 搬箱分级测试手册

适用 `sim2real` · G1 EDU U2 · 29 关节、原厂被动橡胶手、Orin NX、Gemini 335（35° 支架）、倒装 Mid-360

**首次到场建议先做到第 6 步。** 前六步不发送关节指令。第 7 至 10 步会接管实机，每次只运行一级。请逐段执行，核对结果再继续。

| 步骤 | PC2 命令 | 观察重点 |
|---|---|---|
| 1 | 两端核对文件 | 本版代码、模型和配置 |
| 2 | `bash run_real.sh check` | 板端离线检查 |
| 2A | `bash run_real.sh camera` | 只读取 120 帧 Gemini 数据，可悬空 |
| 2B | `bash sim2real/env/setup_orin_env.sh --verify-orbbec` | 离线核对 SDK，不占用相机 |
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

**PC2 现场检查**　保持 g1_onboard_server 的 Gemini 335 RGB-D 服务运行。禁止抢占 USB、停掉头部服务或同时打开相机。下方性能调优仅由有权限的现场人员按需执行。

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

只输入真实机器人状态网卡名。控制侧使用 DDS 域 0。确认 Linux aarch64、Python 3.8+、TensorRT 8.5.x，以及 NumPy、SciPy、PyYAML、OpenCV、ONNX Runtime、PyCUDA 和 unitree_sdk2py 均在控制环境可用。

```bash
bash run_real.sh check
```

预检会先用本机 g++ 编译 C++14 深度模块，再运行测试。若两份 Generator 引擎未备齐，预检会在本机用 trtexec 构建。脚本检查文件、依赖、YOLOE 模型、离线测试、模拟深度、200 步模拟自主控制和 200 步悬空指令。若 trtexec 不在默认位置，在当前终端将 `TRTEXEC` 设为其绝对路径。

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

### 2A　Gemini 335 悬空只读检查

PC2 终端 A，Linux Bash。进入新包根目录，激活原有环境后运行以下命令。此项可先于完整离线检查单独执行，无需 DDS 或原厂运控切换。

```bash
source ~/fusion-venv/bin/activate
bash run_real.sh camera
```

确认报告中的 `transport`。默认 `auto` 在启动时优先读同用户的 `/dev/shm/fusion-gemini335-<uid>.v1`，文件不存在时才使用本机 8765 端口的 HTTP 快照。已选定的共享内存失效、时间戳回退或图像过期时会停止，不会在运行中切换数据源。两条路径都检查帧号、RGB-D 时间差（≤20 ms）、内参及非空深度。共享内存生产端从已对齐的同一对图像写入最新帧，跳过 HTTP、PNG 和 Base64。读取冲突时允许跳帧，采集服务不会等待读者。

采集 120 个不同图像对，在 Logs 目录保存 summary.json、gemini_rgb.jpg 和 gemini_depth_mm.png。现场筛查要求至少 15 帧/秒、帧间隔小于 200 ms、每帧非零深度至少 10%。这些阈值仅用于排除明显取流故障。相机原图 848×480，按偶数像素抽样至 424×240，同步缩放实测内参。默认外参采用支架模型的 RGB 光心。服务缺失时停止，禁止自动切换到另一台相机。

**只读性能复测**　PC2 终端 A，Linux Bash。在包根目录激活上述环境后，如需强制验证共享内存并提前编译深度模块，运行以下命令。第一行只在当前终端选定共享内存。第二行编译或复用本机缓存，应显示 `Depth accelerator`。第三行的报告应显示 `transport=shm`，同时记录取帧耗时中位数和 P99。若只想对照旧链路，单次使用 `FUSION_GEMINI_TRANSPORT=http bash run_real.sh camera`。后续更换传输方式、模块或模型需重新验收。

```bash
export FUSION_GEMINI_TRANSPORT=shm
python3 -m scripts.sim2real.depth_native
bash run_real.sh camera
```

**机载服务维护**　已有共享内存的 PC2 不需要重装。仅在未安装发布端且服务源码匹配的新机上，可在上述 Linux Bash 环境用 `python3 -m scripts.sim2real.install_gemini_shm` 检查兼容性，默认不修改文件。经现场授权、机器人可靠支撑、遥操作、手部及相机用户均已停止后，维护人员才可加 `--apply` 安装。程序备份原服务到 `~/g1-bringup/g1_onboard_server.py.before-fusion-shm` 并加入发布模块，不自动重启。按现场规程重启 `g1-onboard-teleop.service` 会中断相机和手部接口，之后复核头部彩色、深度和双腕相机。回退时在相同维护条件下先核对备份与当前版本，恢复原服务文件并重启，再复验各接口。

**验收限制**　check 的模拟深度仍是旧 D435i 基准，只能检查算法回归。camera 不验证长度精度、支架外参、手眼坐标或实机动作。地面无法约束水平平移和偏航，仍须用多个已知箱位核对。悬空时只做取流，禁止写入地面标定。

### 2B　独立安装或验证 Orbbec SDK

PC2 终端 A，Linux Bash。在已解包的 Fusion 根目录执行。原有 `~/fusion-venv` 已经安装 SDK 时只需验证。下方命令检查 3.8 解释器、绑定 2.1.3、底层 SDK 2.10.6、XML 配置和反投影计算。预期看到两行 `[OK]`，不访问 USB、不启动相机、不改变依赖。

```bash
bash sim2real/env/setup_orin_env.sh --verify-orbbec
```

仅在重建基础 Python 3.8 环境后需要补装时使用下一段。把桌面的 `Orbbec_SDK_py38` 目录放到 PC2 主目录，或将 `--wheelhouse` 后的路径替换为已留存的 ARM64 wheel 所在目录。安装工具只从这个目录安装指定哈希的官方 wheel，跳过依赖解析，随后自动验证。可在能访问 PyPI 的 PC2 省略 `--wheelhouse` 及其路径。已安装其他版本时停止，不降级。

```bash
bash sim2real/env/setup_orin_env.sh --orbbec-only --wheelhouse "$HOME/Orbbec_SDK_py38"
```

普通环境安装与 SDK 独立分开。板端使用系统 OpenCV。精简环境的 `pip check` 仍可能报告 `av`、`open3d`、`pygame`、`pynput` 和 pip 版 `opencv-python` 缺失。不要为消除这些提示覆盖 JetPack 依赖。头部 USB 仍由 3.11 服务独占，3.8 客户端通过共享内存读取。

### 最近一次机载只读复测

以下为 2026-12-20 机载时间、版本 `061001b` 的历史结果，仅用于对照，不能代替本包验收。计时从机载 SDK 收到帧开始，不含曝光、传感器内部处理及此前的 USB 传输。

| 指标 | 结果 |
|---|---|
| 共享内存读取深度 | 29.76 FPS，SDK 到客户端中位数 15.62 ms，P99 为 18.23 ms |
| HTTP 深度对照 | 23.12 FPS，SDK 到客户端中位数 69.14 ms |
| 60 秒无锁定全图搜索 | 1,782 个结果，29.70 FPS，检测 P99 为 7.50 ms |
| 按 50 Hz 读取 | 新结果首次读取中位帧龄 31.03 ms，含重复帧中位数 38.22 ms、P99 为 68.55 ms |
| 机器人状态 | 开启和关闭 Fusion 检测时，各有 3 次 LowState 超过 40 ms，仍待排查 |

上次地面检查误差约 4.88° 和 7.55 cm，未通过。箱位超出起始范围，实际连续选箱验收未完成。现场条件未满足时保持只读，待地面、选箱、整机预检、状态时效及独立防护等问题逐项核实后再进入运动阶段。

## 3　A 终端检查地面

**仅在现场条件满足后执行。** 机器人在原厂控制下稳定站立，双脚着地，支架固定。使用平整硬地，前方地面净空，移走箱子及遮挡物，人员撤离。悬空、软垫、有人靠近或支架松动时暂停。地面只能约束横滚、俯仰与高度误差，水平位置和偏航仍要用已知箱位复核。

**首次检查**　PC2 终端 A，Linux Bash。在新包根目录激活环境并设置核实过的 `G1_IFACE`。先运行不带写入参数的检查，读取深度与 LowState，不接管运控。每次启动地面检查都会先作废旧的地面和视觉记录。

```bash
bash run_real.sh ground
```

退出码为零、`valid=true`、倾角误差小于 1.0°、高度差绝对值小于 0.015 m，并出现 `Gemini ground passed` 才算通过。通过时程序在 `sim2real/logs/real/gemini_ground_pass.json` 记录本机、网卡、相机配置、传输方式、标定与相关代码的指纹，以及时间、实测误差和日志目录名。若原有参数已经通过，无需重写。

**需要校正时**　仅当在上述条件下重复测得稳定的安装角偏差，并已核实地面和支架时，在同一 PC2 Bash 终端执行下列命令。若没有有效平面或高度异常，先检查现场条件。不要套用历史报告中的角度。写入前如已有单机标定，先留一份副本。

```bash
calib=sim2real/configs/gemini335_calib.yaml
if [ -f "$calib" ]; then cp -p "$calib" "$calib.$(date +%Y%m%d-%H%M%S).bak" || exit 1; fi
bash run_real.sh ground --write_local_calib
```

程序根据首帧建议修正横滚和俯仰，保留偏航与平移。用另外 3 个递增帧号和新鲜 LowState 复测候选修正，三帧均满足原门限后才替换单机 YAML。复测失败时原文件不变。看到 `Candidate saved` 表示参数已保存，显示的首帧误差属于写入前，`verification` 为候选值复测。此步骤不会签发通过记录。

**重新验收**　保持相同现场条件，在 PC2 Bash 重新读入单机参数。下方先独立检查地面，通过后才运行完整离线预检，更新绑定新标定的 `orin_pass.json`。任何一步失败都应停止后续测试，不能复制旧记录。

```bash
bash run_real.sh ground && bash run_real.sh check
```

**记录何时失效**　地面记录缺失、损坏、误差越界或指纹不符时，Gemini 的 `vision`、`stand-vision` 和 `carry` 在读取硬件或请求接管前停止。跳过悬空等待也不能跳过地面验收。第 9、10 步还要通过第 4 步的匹配选箱验收。重新运行选箱会作废旧的视觉记录，保留地面记录。程序无法自动识别手动挪动支架或更换同型号相机，发生这类变化后必须重新执行本节。无相机的第 7、8 步仍按原流程逐级验收。

## 4　A 终端只读识别箱子

地面检查通过后再摆箱。箱心需在前方 0.50–1.20 m、左右各 0.35 m 内。初试用 34 × 30 × 28 cm、0.40 kg 轻箱，长边朝前。以初始躯干垂直投影为原点，X 向前、Y 向左。先只读比较 0.75、0.80、0.85 m 三个距离，确保箱顶完整可见。下文 0.80 m 仅为示例，实际距离须经过尺量、策略接近能力和防坠范围核验。人员撤离后执行。

```bash
bash run_real.sh vision
```

1. 独立执行三次，检查 `center_m` 与尺量箱心。Z 为离地高度，约 0.14 m。长边角度 `long_axis_deg` 按 180° 等价。项目目标为位置误差 < 2 cm、角误差 < 3°。
2. 两侧加入不遮挡纸箱且不侵入手脚区域的普通杂物，重复并记录结果。取走纸箱时机器应拒绝确认。无箱测试报错符合预期。
3. 双箱先限于只读测试。两只合格箱子都被识别且未指定取箱区域时应拒绝。确认指定箱子时用下面的命令。

```bash
bash run_real.sh vision --pickup_xy 0.80 0
```

取箱区域半径 0.10 m。程序跳过 3 个新图像对，YOLOE 连续三帧确认后客户端只取深度，服务继续同步 RGB-D。Gemini 视觉在独立进程运行，主进程只交换运动学快照与检测结果。沿用 55 mm 三维欧氏聚类半径。锁定后按预测箱心投影出局部区域，保留原采样网格及箱体运动余量。局部不可靠时回到全图并核对 12 cm 跳变限制，不能任意切换目标。

只读选箱后采样 40 帧，要求持续有效、深度检测 P99 小于 12 ms、交付至少 15 帧/秒。查看 `roi_hits`（局部直接命中帧数）、`mean_search_fraction`（最终搜索区域平均占比，全图计 1）、`tracking_p99_ms`（纯检测）与 `tracking_age_p99_ms`（检查程序读到结果时的估计帧龄）。该帧龄不含完整曝光及传感器内部流水线，检测计时不含初始 YOLOE。重新运行 ground 或 vision 会作废上次视觉通过记录。第 9、10 步要求本机以相同配置、YOLOE 模型和取箱参数通过 vision。每次移动支架、更换相机或改变摆位后重新标定和验收。识别功能不提供避障。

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
  3. 对 `stand` / `stand-vision` / `carry`，程序先在**悬空预备态**以 `2.5 s` 余弦平滑拉到 `default_joint_pos` 并稳定保持（期间 `stand-vision`/`carry` 后台同步完成 Gemini 335 三帧预读，不消耗 `max_steps` 计数）；
  4. 终端打印 `[G1 Onboard] 悬空预备就绪` 后，缓慢下放吊绳使双脚稳固触地（保持龙门防坠，人员撤出运动范围，禁止徒手扶接），按 **`Enter`（或 `]`）** → 保持 250 Hz `LowCmd` 发送线程运行，切入 50 Hz 闭环稳站（`2.5 s` `STARTUP_RAMP` 期间自动完成接地后 YOLOE 3 帧选箱、转入客户端深度跟踪与落地 LIO 世界原点标定）；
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
bash run_real.sh stand-vision --pickup_xy 0.80 0
```

现场确认词为 `START stand-vision`。悬空预备态完成 2.5 s 默认站姿拉起（同时后台自动消化完 Gemini 335 三帧预读）；下放吊绳双脚触地后按 **`Enter`** 无缝进入 50 Hz 闭环稳站（落地后 2.5 s 内自动完成 YOLOE 3 帧纸箱确认并转入客户端深度跟踪，共 500 个周期，不启动搬箱规划）。观察机器人有没有因视觉线程失稳，核对无 `initial_box_unconfirmed`、`vision_timeout`、`camera_timeout` 且控制周期达标。如已调整箱位，`vision`、`stand-vision`、`carry` 三次均使用同一组实测取箱坐标。

**退场按第 8 步执行**，等待 `WAIT_SUPPORT` 后核实承重，分两次按 `y` 和 `Enter`。

## 10　单箱短距离搬运，最多约 30 秒的控制循环

**注意**　搬箱仍按原有时限退场，没有静站的承重确认等待。未验证持箱、超时和故障退场防护前不要执行。

先使用空旷场地。确认 B 终端仍在正常运行且已完成第 5 步的三项现场核对（Mid-360 目的 IP、倒装 `2.3°` 倾角方向、满载并发 `check`）。若已关停，先重复第 5、6 步。将机器人挂于龙门架进入**悬空调试态（`owner == ""`）**，确认箱子摆放在落地正前方对应 `--pickup_xy` 位置，检查手掌空间、整条路线、目标区域和随动防坠。除 `0.40 kg` 轻箱外，通道内不摆杂物。按实际任务事先记录可接受的放置误差。

| 参数 | 本例含义 |
|---|---|
| `--pickup_xy 0.80 0` | 示例为躯干前方 0.80 m，左右居中。仅在该位置验收通过后使用 |
| `carry 1.25 0 0.14` | 最终箱心在落地稳站后建立的坐标系前方 1.25 m、横向 0 m、离地 0.14 m |
| 预计箱心位移 | 1.25 − 0.80 = 0.45 m，小于内部 0.55 m 锁存阈值。须实测搬运距离和最终误差，不可用锁存判断成功 |

```bash
bash run_real.sh carry 1.25 0 0.14 --pickup_xy 0.80 0
```

1. 程序先收 100 个定位包。核对目标坐标、网卡、UDP 结果、现场状态后，手输 `START carry`。
2. 悬空预备态用 `2.5 s` 拉至默认站姿并完成 Gemini 335 三帧预读；缓慢下放吊绳使双脚稳固触地后按 **`Enter`** 无缝切入 50 Hz 闭环稳站；落地稳站 `2.5 s` 内程序自动用真实接地姿态完成 YOLOE 3 帧选箱、转入客户端深度跟踪、并以落地稳态重置 `FAST-LIO2` 世界原点，确认通过后自动启动搬箱规划。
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

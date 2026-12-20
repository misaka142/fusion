# Fusion G1 实机一站式部署与安全测试手册（新版连续闭环流程）

适用：`sim2real` · Unitree G1 EDU 进阶版（`G1edu-U2`，29 自由度，`mode_machine=5`，`mode_pr=0`）· 原厂 170 g 被动橡胶手（无灵巧手）· PC2 Jetson Orin NX（`192.168.123.164`，网卡 `eth0`，`Python 3.8.10` `~/fusion-venv`）· Gemini 335（`shm` 30 FPS，35° 支架）· 倒装 Livox Mid-360S（`192.168.123.120`）

---

## 核心升级与安全红线（必读）

本手册将原 10 个零散阶段精简为 **“1 个常驻定位后台 + 1 个纯只读预检 + 1 个连续实机闭环会话”**，彻底消除反复起吊、定时掉阻尼和弯腰扯离地三大现场痛点：

1. **龙门吊绳弯腰余量红线（解决弯腰离地）**
   - 弯腰抱箱时，机器人骨盆会在 `< 1 s` 内骤降 **`25 ～ 35 cm`**（从 `~0.76 m` 降至 `~0.43 m`），靠人盯着临时放绳反应一定来不及，会把机身扯离地面导致失稳。
   - **硬性操作规范**：在落地稳站并进入 `SEARCH_AND_STAND`（原地稳站等箱，此时机器人绝对不动）后，安全员必须**一次性把吊绳下放 `40 ～ 45 cm` 松弛余量**（确保蹲到最低时挂钩绝不吃力，同时一旦真翻倒，头/躯干在撞地前仍会被吊绳兜住），然后再放置纸箱！
2. **全程取消定时自动切阻尼（唯一主动阻尼入口为 `o` / `L2+B`）**
   - 所有实机模式均**不再因为运行步数到点或放箱完成而自动切阻尼**。任务完成、箱子被拿走、雷达/规划软异常等情况一律平滑回 **50 Hz 双脚闭环稳站**。
   - **正常退场唯一入口**：安全员先拉紧吊架承重 → 按终端 **`o`** 键（或遥控器 **`L2 + B`**）立刻切入调试纯阻尼保持模式（全 29 关节 `kp=0, kd=8.0`，绝不切回原厂、绝不闪零力矩）→ 挂稳后按 **`Enter`** 退出保存日志。
   - *(硬件保命底线保留：仅在真翻倒超倾角 `|Roll|>45° / Pitch<-35° / Pitch>95°`、关节飞车 `>28 rad/s`、`LowState` 断联 `>100 ms` 或输出 `NaN` 时，由 `SafetyGuard` 立即自动纯阻尼保护电机。)*
3. **极简 3 控制交互**
   - **落地开启**：悬空验收通过、放绳双脚触地后按 **`Enter`**（或 `]`）切入 50 Hz 闭环稳站，自动完成地面与雷达核验后进入自动搜箱待命（有箱/无箱均可，箱子静止锁定 `1.5 s` **免按键自动出发**；未抱箱前移走箱子会自动重启 YOLOE 找新位置）；
   - **随时暂停 / 恢复**：单键 **`p`** 或 **`Space`** —— 空手暂停回自然双脚稳站；**抱箱暂停**将下肢与腰部平滑站直、同时锁定双臂夹持角并维持 `contact_intent=1.0`；再按 `p` / `Space` 无缝恢复；
   - **全局急停阻尼**：随时按 **`o`** 或遥控器 **`L2 + B`**。
4. **模式不靠猜与新功能实机验证边界**
   - 启动前必须通过 `g1-mode-console`（`http://127.0.0.1:8875`）确认 **`owner == ""`（调试模式）**、29/29 关节 `motorstate == 0`、`rt/lowcmd` 静默 `≥ 2 s`。
   - **客观验证边界声明**：以下三项新增能力已完成离线单元测试验证，**首次上真机必须在龙门防坠保护下用 `0.40 kg` 轻纸箱逐项验证**：
     - 行进中动态按 `p` 暂停切回双脚稳站（单脚迈步瞬间需 `0.3~0.8 s` 收脚落稳）；
     - 抱箱中按 `p` 维持双臂抱箱站立（原厂为被动橡胶手，在刚弯腰未抱稳瞬间暂停仍有滑落风险，已抱至胸前行走时最稳）；
     - 中途移箱视觉重捕获（受 Gemini 335 水平 `87°` 视野限制，箱子移出视野外会原地稳站等箱，放回前方 `0.45~1.40 m`、`±0.50 m` 区域内即可自动重追）。

---

## 总览流程表

| 步骤 | 执行终端 | 核心命令 | 是否控电机 | 验收目标 |
|---|---|---|---|---|
| **0A** | Windows PowerShell | 启动 `g1-mode-console` 只读面板（`8875`） | 否（只读） | 实时监看 `owner == ""`、29 关节 `motorstate == 0` |
| **0B** | PC2 终端 B（ROS 2 Foxy） | `bash run_real.sh localization` | 否（常驻） | Mid-360S + FAST-LIO2 + 10 Hz UDP 桥持续在线 |
| **1** | PC2 终端 A | `bash run_real.sh preflight` | 否（只读） | 一次通过代码时效性/SHA256、离线检查/TRT、相机、遥控、Tracker 50 Hz、雷达 UDP |
| **2** | PC2 终端 A | `bash run_real.sh session --move_xy 0.90 0` | **是（连续闭环）** | 单进程无缝走完 `hanging → stand → ground+雷达 → 稳站等箱(放足45cm吊绳) → 自动搬箱/移箱重追/p暂停 → o阻尼退场` |
| **3** | PC2 终端 A / Windows | `bash run_real.sh report <run.npz>` | 否（只读） | 核对运行报告、打卡现场验收表、打包日志 |

---

## 步骤 0：只读监控面板与雷达定位后台

### 0A. 开启 `g1-mode-console` 只读监控（Windows 本地 PowerShell）
```powershell
ssh -t -o ExitOnForwardFailure=yes -L 127.0.0.1:8875:127.0.0.1:8875 unitree@192.168.123.164 'cd ~/g1-bringup/g1-mode-console && python3 console.py serve --port 8875'
```
- **作用**：将 PC2 的只读模式调试台映射到本地 `127.0.0.1:8875`（避开相机服务 `8765` 端口），全程只读旁观不抢占控制权。
- **关键参数**：`-L 127.0.0.1:8875:127.0.0.1:8875` 仅绑定回环地址；`-o ExitOnForwardFailure=yes` 端口被占时立即报错。
- **预期结果**：浏览器打开 `http://127.0.0.1:8875` 显示「实机会话 · 只读」，能实时看到 `owner`、`rt/lowstate` 和 29 关节 `motorstate == 0`。

### 0B. 启动常驻雷达定位链（PC2 终端 B，Linux Bash）
新开 **PC2 终端 B**，保持在干净的 ROS 2 Foxy 环境（登录若弹出选择选 `1/foxy`，且不要激活 `~/fusion-venv`）：

```bash
type deactivate >/dev/null 2>&1 && deactivate || true
unset ROS_DISTRO ROS_ROOT ROS_PACKAGE_PATH ROS_MASTER_URI ROS_VERSION ROS_ETC_DIR ROS_LOCALHOST_ONLY PYTHONPATH LD_LIBRARY_PATH CMAKE_PREFIX_PATH PKG_CONFIG_PATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd '<REMOTE_DIR>/fusion-g1-runner'
source /opt/ros/foxy/setup.bash
source ~/fusion_ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=42 ODOM_FRAME=imu
bash run_real.sh localization
```
- **作用**：绑核 `6-7` 启动 Livox Mid-360S 驱动、倒装点云核验、`FAST-LIO2` 建图与 10 Hz UDP 桥（`127.0.0.1:28510`）。
- **关键参数**：`ROS_DOMAIN_ID=42` 隔离宇树 DDS 域 0；`ODOM_FRAME=imu` 对齐上游里程计原点；`<REMOTE_DIR>` 为本次部署目录（如 `/home/unitree/fusion-run.XXXXXX`）。
- **预期结果**：打印 `Raw cloud: {"valid": true, "is_inverted": true, ...}` 且最终停留于 **`Keep this terminal running`**。保持终端 B 在前台常驻，切回终端 A。

---

## 步骤 1：机载环境激活与一站式只读预检（不动电机）

*(若刚从 Windows 打包上传了新版本，先按原校验命令核对 `fusion-g1-runner.tar.gz.sha256` 并解压进入 `fusion-g1-runner` 目录。)*

在 **PC2 终端 A（Linux Bash）** 执行：

```bash
cd '<REMOTE_DIR>/fusion-g1-runner'
source ~/fusion-venv/bin/activate
export G1_IFACE=eth0
sudo jetson_clocks
sudo sysctl -w net.core.rmem_max=26214400 net.core.wmem_max=26214400 net.core.rmem_default=8388608
bash run_real.sh preflight
```
- **作用**：锁高频、调大 UDP 接收缓冲，然后一次性以**纯只读、零 `LowCmd`**方式完成全部 6 项上线前预检：
  1. **机载代码时效性与完整性**：校验 `REVISION.txt`（打印版本号、构建距今时长，超 7 天给 `[WARN]`）与 `SHA256SUMS` 逐文件哈希；
  2. **离线算力与 TRT 引擎**：比对 `orin_pass.json` 指纹；一致则秒过，代码/配置有改动则自动跑完离线回归单测并编译缺失的 TensorRT 8.5 FP16 引擎；
  3. **Gemini 335 相机**：验证 `transport=shm`、帧率 `≥ 15 FPS`、有效深度与时间戳同步；
  4. **实体遥控器**：在吊架承重下提示按下并松开安全按键验证链路在线（若本轮已验证过遥控可加 `--skip_remote`）；
  5. **Tracker 50 Hz 只读推理**：连真实 `LowState` 跑 250 步（5 s），不发 PD 指令，核验帧率 `≥ 45 Hz` 与输出有限；
  6. **FAST-LIO2 雷达 UDP**：接收 100 个 10 Hz 定位包并核验无断流、无漂移。
- **关键参数**：`--skip_remote` 跳过遥控器交互按键；`--skip_udp` 跳过雷达检查；`--force_check` 强制重跑完整离线测试。
- **预期结果**：末尾打印 **`PREFLIGHT PASSED (read-only, zero LowCmd)`**，全绿放行。若其中某项失败，终端会直接给出对应的单点排障命令（见附录）。

---

## 步骤 2：一站式连续实机搬箱会话（不退进程、不反复起吊）

### 启动前核对（30 秒）
1. 机器人已换装原厂被动橡胶手，悬挂在龙门架上、**双脚离地 `5 ～ 15 cm`**、机身竖直；
2. 浏览器 `http://127.0.0.1:8875` 实眼确认 **`owner == ""`（调试模式）**、29/29 关节 `motorstate == 0`、`rt/lowcmd` 静默 `≥ 2 s`；
3. 终端 B 的 `localization` 仍在正常输出，前方通道净空（初始前方可空地，也可先不放箱子，落地验完地面外参后再放）。

### 启动命令（PC2 终端 A，Linux Bash）
```bash
bash run_real.sh session --move_xy 0.90 0
```
- **作用**：在**同一个永不断帧的 50 Hz 进程**内无缝串联原 `hanging → stand → ground + 雷达 → vision + carry`，全程绝无定时自动切阻尼。
- **关键参数**：
  - `--move_xy 0.90 0`（默认）：无论你把纸箱放在前方 `0.50 m` 还是 `1.10 m`，启动时均以**实测箱心位置为基准往前搬 `0.90 m`**（彻底杜绝写死绝对坐标与起点撞车导致不弯腰）；如需指定固定世界终点可改用 `--target_pos_w 1.75 0 0.14`（两者互斥，且强制校验净搬距 `≥ 0.55 m`）；
  - `--box_settle_sec 1.5`（默认）：箱子在视野内连续静止 `1.5 s` 后免按键自动出发（防止人手放箱未撤出就抢跑）；
  - `--release_motion_switcher`：仅当当前仍为 `owner == "ai"` 且已悬空阻尼时使用（确认短语变为 `RELEASE session`）。

### 分步实时操作与现象对照

| 会话阶段 | 终端提示与机器人状态 | 操作员 / 安全员动作 |
|---|---|---|
| **2.1 确认启动** | 打印红线提示与 `输入 START session 才执行 >` | 核对无误输入 **`START session`** 回车 |
| **2.2 `PRE_HANGING`（悬空验收）** | 2.5 s 柔和拉至默认站姿，打印 **`[PRE_HANGING OK]`** 并无限悬空保持 | 肉眼确认四肢对称无抖动 → 缓慢下放吊绳至**双脚稳固触地** → 按 **`Enter`**（或 `]`）切入 50 Hz 闭环站立 |
| **2.3 `GROUND_VERIFY`（落地稳站 + 地面/雷达核验）** | 2.5 s 无缝接管 50 Hz 闭环稳站，自动在线核验 Gemini 地面外参（`< 1.0° / 1.5 cm`）与雷达 UDP | 保持空地静止 3 秒即可自动通过；若打印地面外参超限，保持稳站直接按 **`c`** 原地自动标定并复核 3 帧（不需切回原厂） |
| **2.4 `SEARCH_AND_STAND`（原地稳站等箱）** | 打印 **`[READY]`**；机器人双脚稳站绝对不动，后台持续跑 YOLOE 等箱 | ① **【核心红线】一次性把龙门吊绳下放 `40 ～ 45 cm` 弯腰松弛余量**<br/>② 将纸箱放到机器人前方 `0.65 ～ 1.05 m` 处并立刻撤出通道<br/>③ 箱子放稳静止 `1.5 s` 后，机器人**免按键自动出发** |
| **2.5 `CARRY_ACTIVE`（自主搬运 / 移箱重追）** | 打印 **`[CARRY_ACTIVE]`**；自主走近、弯腰抱箱、搬运 `0.90 m` 并放下 | - **中途移箱**：未抱起前把箱子挪到前方视野新位置 → 自动重启 YOLOE 重追；彻底拿走 → 平滑退回原地稳站等箱<br/>- **随时暂停**：按 **`p`** 或 **`Space`** → 空手切自然双脚稳站 / 抱箱切下肢直立+双臂锁夹持角稳站；再按 **`p`** / **`Space`** 恢复<br/>- **搬完放下**：自动进 `SAFE_STAND` 双脚稳站（绝不掉阻尼），按 **`p`** 可开下一轮 |
| **2.6 主动阻尼退场** | 全程任意时刻等待操作员指令 | 安全员先拉紧龙门吊架可靠承重 → 按 **`o`**（或遥控器 **`L2 + B`**）立刻进 `kp=0, kd=8.0` 调试纯阻尼保持 → 挂稳后按 **`Enter`** 退出并保存 `run.npz` |

---

## 步骤 3：实机现场验收打卡表、日志复核与单点排障

### 3.1 首次实机验收打卡表（有实机时按序逐项验收）

| 用例 | 实机操作步骤 | 通过判据 |
|---|---|---|
| **R1** | PC2 终端 A 运行 `bash run_real.sh preflight` | 打印 `REVISION.txt` 时效性与 `PREFLIGHT PASSED`，零 `LowCmd` |
| **R2** | 启动 `session`，悬空保持 20 s → 落地 `Enter` 过 `GROUND_VERIFY` → 空地静站 60 s | 全程绝不自动切阻尼；地面残差 `< 1.0° / 1.5 cm`；双脚站立稳定 |
| **R3** | 稳站下一次性放足 **`40 ～ 45 cm`** 弯腰吊绳余量 → 放入纸箱后迅速撤手 | 放箱晃动期间机器人不动；放稳静止 `1.5 s` 后免按键自动迈步 |
| **R4** | 空手走近途中按 **`p`** 暂停 → 观察稳站 5 s → 把箱子挪偏 30 cm → 再按 **`p`** 恢复 | 按 `p` 1 s 内平稳收脚双脚站直；恢复后自动重识别新箱位并转向走去 |
| **R5** | 完整走近 → 弯腰抱箱（确认吊绳不拉机身、双脚不离地）→ 抱起行走中按 **`p`** 暂停 → 再按 **`p`** 送至终点放下 | 弯腰不扯离地；抱箱暂停下肢站直且双臂保持夹持不松手；放下后保持双脚稳站不掉阻尼 |
| **R6** | 拉紧吊架承重 → 按 **`o`** 切阻尼 → 挂稳后按 **`Enter`** 退出 | 1 帧内切 `kp=0, kd=8.0` 强阻尼保持，不闪零力矩，不切回原厂，`run.npz` 报告 `passed: true` |

### 3.2 日志复核与打包下载

**PC2 终端 A（Linux Bash）** 查看报告与打包：
```bash
read -r -p 'Full path of run.npz: ' RUN
bash run_real.sh report "$RUN"
archive="../fusion-tests-$(date +%Y%m%d-%H%M%S).tar.gz"
tar -czf "$archive" REVISION.txt sim2real/logs/real && realpath "$archive"
```
- **作用**：输出单次运行的时序、跳变、暂停/重识别次数汇总，并把全部实机日志打包压缩。
- **预期结果**：打印 JSON 摘要与 `.tar.gz` 绝对路径。

**Windows 本地 PowerShell** 下载日志包：
```powershell
$pc2 = Read-Host 'PC2 user@host'
$logPath = Read-Host 'Absolute archive path'
scp ($pc2 + ':' + $logPath) .
if ($LASTEXITCODE) { throw 'Download failed' }
```
- **作用**：将 PC2 上打好的实机黑盒日志下载到本地 Windows 复盘分析。
- **预期结果**：当前目录下出现对应 `.tar.gz` 文件且 `$LASTEXITCODE` 为 `0`。

---

## 附录：单点排障命令与高频问题速查

当 `preflight` 某一项未通过时，可使用保留的独立命令逐项单点排查（均在 **PC2 终端 A** 执行）：

| 失败项 / 现场现象 | 单点排障命令（PC2 终端 A） | 排查要点 |
|---|---|---|
| 代码指纹变化或 TRT 引擎缺失 | `bash run_real.sh check` | 重跑离线单测与 TRT 编译，生成新 `orin_pass.json` |
| 相机取流失败 / `Connection refused` | `bash run_real.sh camera` | 查 `systemctl status g1-onboard-teleop.service`，确认 `transport=shm`、`≥ 15 FPS` |
| 遥控器检测超时 | `bash run_real.sh remote` | 核对遥控器开机配对，并在提示后按下再松开安全键 |
| Tracker 帧率 `< 45 Hz` 或计算超时 | `bash run_real.sh tracker` | 确认 `sudo jetson_clocks` 已生效、无后台高占 CPU 进程 |
| 雷达 UDP 无包或超时 | `bash run_real.sh udp` | 查终端 B `livox.log` / `mapping.log` / `bridge.log`、Mid-360S IP（`192.168.123.120`）与 ROS 域 `42` |
| 仅需单独核验/重标定地面外参 | `bash run_real.sh ground` / `--write_local_calib` | 落地空地平放，`tilt < 1.0°`、`height < 1.5 cm` |
| 仅需单独核验纸箱 YOLOE 分割 | `bash run_real.sh vision` | 核对纸箱位于 `x=[0.35, 1.40] m`、`y=[-0.50, 0.50] m`、箱心高度距 `0.14 m` 在 `±8 cm` 内 |
| 仅需单独复测悬空或静站（均已取消定时阻尼） | `bash run_real.sh hanging` / `stand` | 达到验收步数后继续保持，按 `o` / `L2+B` 才切阻尼 |
| `exit_damp` 恢复原厂前注意 | 仅收工时在 `g1-mode-console` 操作 | 必须等控制程序完全退出、停发 `rt/lowcmd` `≥ 2 s` 且 29 关节静止后执行 |

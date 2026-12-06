# `fusion` 工程 Agent 工作流与服务器训练规范

> 本文件适用于 `fusion`（SuperMimic × SUGAR）工程的日常开发、组内 Linux GPU 服务器训练与任务登记。
> **安全红线**：本仓库为公开 GitHub 仓库（`misaka142/fusion`），**严禁**在任何代码、文档、配置、日志、命令行参数或环境变量中写入服务器登录密码、个人训练密钥（`Personal training key`）或 `Person ID`。

---

## 一、研发与训练工作流

当前采用 **“本地 Windows 编写与调试 → 推送 GitHub (`v2-speed-opt`) → 组内 Linux GPU 服务器 `git pull` 并经 `trainreg` 认证启动训练 → `scp` 下载权重回本地 MuJoCo 验证”** 工作流：

- **本地 Windows（开发与 Sim-to-Sim 验收）**：
  - 保护本机既有的 Conda 环境（如 `DRL_env`），未经确认不得执行覆盖核心包版本的 `pip install -e` 或降级操作。
  - 修改代码并在本地运行单元测试后推送到 GitHub `v2-speed-opt` 分支；大文件目录（`outputs/`、`data/`、`logs/`、`descriptions/`）不提交至 GitHub。
  - 历史旧文件（若外层仓库留存 `remote.py`、`docs/remote-server-*.md`）以及 Colab Notebook（`SuperMimic_SUGAR_Repro.ipynb`）保留作参考/归档；组内服务器训练**直接运行 Bash / Python 脚本，不再使用 `.ipynb` 且无需每次重装环境**。
- **组内 Linux GPU 服务器（训练与 Rollout 采样）**：
  - 硬件：Ubuntu 22.04.2 LTS | 8 × RTX 4090（48 GB/卡）| 192 核 CPU | 503 GiB 内存 | `/home` 7.0 TB NVMe SSD。
  - 无 Docker / 无 `sudo` 权限，采用完全独立的 Conda 环境 **`yxm_fusion`**（不修改共用 `base` 环境及 `~/.bashrc`，不触碰同组其他成员的文件与进程）。
  - 严禁直接在服务器修改受 Git 追踪的源码文件，避免后续 `git pull` 冲突。
- **源码与验证规范**：
  - 未经实际运行验证，不宣称代码或配置可以直接用于训练或部署。
  - 保持 `scripts/supermimic/train.py` 与 `scripts/sugar_il/train.py` 源码纯净：**绝不**在 `.py` 源码内硬编码 `trainreg` 钩子或个人标识（`tests/test_supermimic_fusion.py` Test 17 对此有显式断言）；统一在外部命令行通过 `trainreg run -- ...` 启动。
  - 给用户提供可执行命令时，明确区分 **Windows 本地 PowerShell** 与 **Linux 服务器 SSH 终端（Bash）**，并附带作用、关键参数与预期结果。

---

## 二、服务器目录结构与环境使用速查

### 1. 目录布局（`/home/airsea/YXM/`）
```text
/home/airsea/YXM/
├── env.sh                        # 一键激活 yxm_fusion 并配置 PYTHONPATH / MUJOCO_GL=egl / CUDA_VISIBLE_DEVICES
├── constraints.txt               # 硬版本约束（锁死 torch==2.7.0+cu128、numpy==1.26.0、protobuf<6.0）
├── IsaacLab/                     # IsaacLab v2.3.0（可编辑安装进 yxm_fusion）
├── resume_stage8b_54d_prec.sh    # 仓库外备份的 Stage 6.2 -> 6.4 -> 8B 一键衔接脚本
└── fusion/                       # Git 仓库（v2-speed-opt 分支；sugar_rl / sugar_il 为 --no-deps -e 可编辑安装）
    ├── descriptions/             # Unitree G1 29-DoF URDF 与网格资产
    ├── data/OmniCarryBox/        # 177 条参考轨迹 + box_spec.json + obj_aligned.usda
    └── outputs/CarryBox_sm_v3_palmgrasp_lafan_full/
        ├── ckpts/                # 模型权重（refiner.pt、tracker_stand_ft.pt、generator.ckpt 等）
        └── logs/                 # 训练日志与 TensorBoard tfevents
```

### 2. 已锁定的核心环境（`yxm_fusion`）
- 路径：`/home/airsea/miniconda3/envs/yxm_fusion`
- 版本：Python `3.11.18` | `torch==2.7.0+cu128` | `torchvision==0.22.0+cu128` | `isaacsim[all,extscache]==5.1.0.0` | `IsaacLab v2.3.0` | `rsl-rl-lib==3.0.1` | `tensordict==0.8.3` | `numpy==1.26.0` | `zarr==2.18.7` | `numcodecs==0.15.2` | `diffusers==0.43.0` | `accelerate==1.16.0` | `mujoco==4.1.0` | `tensorboard==2.20.0`
- 如需补装新 Python 包，**必须**带上 `-c /home/airsea/YXM/constraints.txt`，防止子依赖将 `torch` 误升至不兼容当前驱动的 `cu13` 或将 `numpy` 升至 `2.x`：
  ```bash
  uv pip install --python "$(which python)" -c /home/airsea/YXM/constraints.txt <新包名>
  ```

### 3. 日常代码同步与环境激活
- **Windows 本地 PowerShell**（改完代码推送）：
  ```powershell
  cd D:\robot\rework\fusion
  git add <修改文件>
  git commit -m "<说明>"
  git push origin v2-speed-opt
  ```
- **Linux 服务器 SSH 终端**（先查空闲 GPU，再激活环境并拉取最新代码）：
  ```bash
  nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv
  source /home/airsea/YXM/env.sh <空闲GPU号>   # 例如 source /home/airsea/YXM/env.sh 2
  cd /home/airsea/YXM/fusion
  git pull origin v2-speed-opt
  ```
- **产物上传 / 下载（Windows 本地 PowerShell）**：
  ```powershell
  # 上传权重至服务器（将 <SERVER_USER>@<SERVER_HOST> 替换为实际登录地址）
  scp "D:\robot\rework\fusion\outputs\CarryBox_sm_v3_palmgrasp_lafan_full\ckpts\<权重文件>" `
    <SERVER_USER>@<SERVER_HOST>:/home/airsea/YXM/fusion/outputs/CarryBox_sm_v3_palmgrasp_lafan_full/ckpts/

  # 从服务器下载训练完成的权重回本地
  scp <SERVER_USER>@<SERVER_HOST>:/home/airsea/YXM/fusion/outputs/CarryBox_sm_v3_palmgrasp_lafan_full/ckpts/<权重文件> `
    "D:\robot\rework\fusion\outputs\CarryBox_sm_v3_palmgrasp_lafan_full\ckpts\"
  ```
- **TensorBoard 远程查看**：服务器运行 `tensorboard --logdir /home/airsea/YXM/fusion/outputs/CarryBox_sm_v3_palmgrasp_lafan_full/logs --port 6006 --bind_all`，本地 PowerShell 运行 `ssh -N -L 6006:localhost:6006 <SERVER_USER>@<SERVER_HOST>`，浏览器访问 `http://localhost:6006`。

---

## 三、服务器训练命令强制 `trainreg` 替换规则（v1.3）

**硬性规定**：在组内服务器上启动任何训练任务时，**所有原始训练命令都必须通过 `trainreg run -- <原完整训练命令>` 进行替换包装**，不得直接裸跑训练命令，不得直接写入任何 `dengji.txt`。

- 本项目默认公开额度查询标识：`name_id = yexiaoming`（**仅用于公开只读余额查询**；启动训练时的身份与扣费完全由用户在自己终端输入的个人训练密钥决定，严禁将 `--name-id` 传给 `trainreg run`）。

### 常用命令替换对照表（Linux 服务器 SSH 终端）

| 任务场景 | 原训练命令（禁止在服务器直接裸跑） | 替换后的标准认证启动命令（必须使用） |
| :--- | :--- | :--- |
| **一键衔接 Stage 6.2→6.4→8B** | `bash scripts/server/resume_stage8b_54d_prec.sh` | `trainreg run -- bash scripts/server/resume_stage8b_54d_prec.sh` |
| **指定显存参数衔接** | `ROLLOUT_ENVS=1024 bash scripts/server/resume_stage8b_54d_prec.sh` | `trainreg run -- env ROLLOUT_ENVS=1024 bash scripts/server/resume_stage8b_54d_prec.sh` |
| **全 5 阶段流水线** | `bash train_fusion.sh CarryBox sm_v3_palmgrasp_lafan_full` | `trainreg run -- bash train_fusion.sh CarryBox sm_v3_palmgrasp_lafan_full` |
| **SuperMimic RL 训练** | `python -u scripts/supermimic/train.py --task ...` | `trainreg run -- python -u scripts/supermimic/train.py --task ...` |
| **Diffusion Generator 训练** | `python -u scripts/sugar_il/train.py --config-name ...` | `trainreg run -- python -u scripts/sugar_il/train.py --config-name ...` |
| **显式指定 GPU 启动** | `CUDA_VISIBLE_DEVICES=2 python -u ...` | `trainreg run -- env CUDA_VISIBLE_DEVICES=2 python -u ...` |
| **附带任务元数据启动** | — | `trainreg --metadata /abs/path/task.json run -- <原完整训练命令>` |

*(注：`trainreg` 不设置也不覆盖 `CUDA_VISIBLE_DEVICES`，原训练命令自行通过 `source ~/YXM/env.sh <GPU号>` 或 `env CUDA_VISIBLE_DEVICES=<GPU号>` 选择空闲卡；独立采样服务自动识别实际显存与 SM。`--metadata` 必须放在 `run` 之前。)*

---

## 四、`trainreg` v1.3 完整操作与 Agent 执行规范

### 1. 公开余额查询（只读、无需密钥、无需 `sudo`）
用户要求查询账户额度时，优先使用结构化 JSON 输出（不写登记文件、不扣费、不启动任务）：
```bash
trainreg balance --name-id yexiaoming --json
```
*(若用户在自己终端忘记 `name_id`，可自行运行交互式 `trainreg balance` 输入密钥查询；Agent 不得替用户执行需要密钥的交互。若用户只提供中文姓名，不得凭拼音猜测 `name_id`。若 Agent 当前仅连本地电脑无法访问服务器，必须明确说明限制并让用户在服务器运行后粘贴非敏感输出，不得将本地失败误报为账户不存在。)*

**JSON 字段含义**：
- `found`：是否找到 `name_id` 对应的人员账户映射；
- `real_name` / `name_id`：显示姓名与数据库账户标识；
- `balancePoints`：当前已结算资源点余额（所有额度**只使用资源点，不展示 GPU 分钟**）；
- `pendingPoints`：已计量但尚未结算的用量；
- `accountEnabled` / `mappingEnabled`：人员账户与该 `name_id` 映射是否启用；
- `registrationEligible` / `eligibility`：是否满足准入条件及原因；
- `authenticationRequired`：启动训练是否需要密钥（恒为 `true`）；
- `queriedAt`：查询时间（`+00:00` 为 UTC，回复用户时换算为北京时间 `+8` 小时）。

### 2. 查询结果判定与回复规则（严禁编造或使用历史静态余额）
准入当前检查已结算余额 **`balancePoints > 0`**（而非 `balancePoints - pendingPoints > 0`），回复时需同时展示 `pendingPoints`；若 `pendingPoints` 接近或超过 `balancePoints`，需提示下一轮结算可能归零，但不要把当前准入规则描述为已拒绝。

1. `found=true, eligibility=eligible`：告知姓名、`name_id`、Resource points 余额、待结算 pending 点数，说明账户和映射均启用、满足当前登记额度条件，并提示实际登记和启动仍需用户在自己终端输入个人密钥并确认。
2. `eligibility=insufficient_resource_points`：说明当前资源点余额为 0、额度不足，无法通过认证入口登记或启动，请联系管理员充值。
3. `eligibility=account_disabled`：说明账户已停用，当前不能登记或启动，请联系管理员。
4. `eligibility=mapping_disabled`：说明该 `name_id` 映射已停用，当前不能登记或启动，请联系管理员。
5. `found=false, eligibility=account_not_found`（退出码 1，`--json` 仍返回 `found=false`）：说明未找到该 `name_id` 映射、无法确认资格，请核对或联系管理员（注意：账户可能已创建但未绑定 `name_id`，不得断言人员账户从未存在）。
6. `Invalid name_id` / 连接失败 / 超时 / 服务不可用 / `unrecognized arguments`：分别如实说明格式错误、连接/服务问题或客户端未升级；不误报为零余额或无账户，不循环重试，**绝不改成手写登记绕过**。

### 3. 登记与启动交互流程（由用户在自己终端完成）
1. 进入 `tmux` 会话并激活环境后，执行 `trainreg run -- <原完整训练命令>`；
2. 出现 `Personal training key (hidden):` 时，**由用户在自己终端输入个人训练密钥**；
3. 验证通过后创建 `REGISTERED` 记录，显示姓名、`name_id`、Resource points 与 `Registered job: auth-...`；
4. 出现 `Start the training command now? [y/N]:` 时，输入 `y` / `yes` 放行启动（写入 `RUNNING`）；输入 `n` 或直接回车则写入 `CANCELLED` 不启动；
5. `trainreg` 等待训练进程退出并自动回报终态（`SUCCEEDED` 退出码 0 / `FAILED` 正非零退出码 / `TERMINATED` 信号退出 / `CANCELLED` 取消），**无需手写结束记录**。
6. 若出现 `Authentication failed`（勿据此猜测余额）、`No unique enabled quota-account mapping`、`Insufficient resource points; registration denied` 或 `Account, mapping or balance changed; start denied`，**禁止改用裸命令直接启动**。

### 4. 可选任务元数据 `task.json`
需要记录任务名称、用途、模型与数据集时，可基于项目证据生成 `task.json`（未知字段填 `"unknown"`，不编造资源估计，**严禁**写入密钥、任务凭据或伪造 `name_id`/`person_id`/`PID`）：
```json
{
  "task_name": "CarryBox Stage 8B 54D Generator 微调",
  "purpose": "使用 tracker_stand_ft.pt 重采并完成 54D+EMA 高精度 80 轮微调",
  "training_files": ["scripts/server/resume_stage8b_54d_prec.sh", "scripts/sugar_il/train.py"],
  "configuration_files": ["source/sugar_il/sugar_il/config/train_generator_workspace.yaml"],
  "dataset": "data/OmniCarryBox + il_dataset_her_54d_prec",
  "model": "54D TransformerForActionDiffusion + EMA",
  "duration_estimate": "unknown",
  "estimate_basis": "尚无本机 RTX 4090 同配置完整日志",
  "log_path": "/home/airsea/YXM/fusion/outputs/CarryBox_sm_v3_palmgrasp_lafan_full/logs/train_generator_54d_prec_ft.log"
}
```
启动方式：`trainreg --metadata /home/airsea/YXM/task.json run -- bash scripts/server/resume_stage8b_54d_prec.sh`。

### 5. `tmux` 长任务与进程绑定规范
```bash
tmux new -s yxm_stage8b
source /home/airsea/YXM/env.sh <空闲GPU号>
cd /home/airsea/YXM/fusion
trainreg run -- bash scripts/server/resume_stage8b_54d_prec.sh
# 输入个人训练密钥并输入 y 确认后，按 Ctrl+B 再按 D 分离会话；重连：tmux attach -t yxm_stage8b
```
- **必须保持 `trainreg` 作为训练任务的父进程**：禁止使用后台 `&`、`nohup`、`setsid` 或守护进程让训练脱离 `trainreg`。
- **每次重启训练都必须重新认证登记**；`Ctrl+C` 结束不会抹掉已计量用量（`pendingPoints` 仍会结算扣除）。
- 若 `trainreg` 遭 `SIGKILL` 或断电异常退出，终态可能未写入，**不要仅凭旧 `RUNNING` 记录认定进程仍存活**。

### 6. Agent 强制禁止事项
- **绝不索要个人训练密钥**；绝不将密钥放入聊天回复、命令参数、环境变量、文件、日志或管道。
- **绝不**用公开查询资格冒充身份认证或替代 `trainreg run` 的密钥验证；只要求查询时不创建任务、不启动训练。
- **绝不**直接写入任何 `dengji.txt`（如 `/var/lib/training-registry/dengji.txt` 或 `/media/abc_disk/admin123/lbh/dengji.txt`）。
- **绝不**使用 `sudo`、管理员列表命令或直接读取登记数据库；认证/绑定失败时不绕过。
- 详细服务器配置与从零复现说明见 [docs/SERVER_TRAINING_GUIDE.md](docs/SERVER_TRAINING_GUIDE.md)。

# SuperMimic × SUGAR 组内 Linux GPU 服务器配置与训练指南

> 本文档记录如何在无 Docker / 无 `sudo` 权限的多卡 Linux GPU 服务器上，使用完全独立的 Conda 环境 `yxm_fusion` 替代 Google Colab（告别 `.ipynb` 与每次重装环境），并保持 **“本地 Windows 改代码 → 推送 GitHub → 服务器 `git pull` 训练 → 下载权重回本地 MuJoCo 验证”** 的标准工作流。
>
> **安全提示**：本仓库为公开仓库，文档中所有 `<SERVER_USER>`、`<SERVER_HOST>` 均请替换为你的实际账号与 IP，**切勿将服务器密码提交至 GitHub**。

---

## 1. 服务器目录结构与已就绪环境

在服务器 `/home/airsea/YXM/` 下已一次性配置完成（与同组其他成员环境及共用 `base` 环境完全隔离，未修改共用 `~/.bashrc`）：

```text
/home/airsea/YXM/
├── env.sh                    # 一键激活 yxm_fusion 环境并设置 PYTHONPATH / MUJOCO_GL / CUDA_VISIBLE_DEVICES
├── constraints.txt           # 硬版本约束（锁死 torch==2.7.0+cu128、numpy==1.26.0，防误升 cu13）
├── IsaacLab/                 # IsaacLab v2.3.0（可编辑安装进 yxm_fusion）
├── fusion/                   # Git 仓库（v2-speed-opt 分支，可编辑安装 sugar_rl / sugar_il）
│   ├── descriptions/         # 已就绪：Unitree G1 29-DoF URDF 与网格资产
│   ├── data/OmniCarryBox/    # 已就绪：177 条参考轨迹 + box_spec.json + obj_aligned.usda
│   └── outputs/
│       └── CarryBox_sm_v3_palmgrasp_lafan_full/
│           ├── ckpts/        # 待上传历史权重：refiner.pt、tracker_stand_ft.pt、generator.ckpt
│           └── logs/         # 训练日志与 TensorBoard tfevents
└── setup_yxm_fusion.log      # 环境安装日志
```

### 已实机验证的核心版本栈（`yxm_fusion`）
- **位置**：`/home/airsea/miniconda3/envs/yxm_fusion`
- **版本**：Python `3.11.18` | `torch==2.7.0+cu128` | `torchvision==0.22.0+cu128` | `isaacsim[all,extscache]==5.1.0.0` | `IsaacLab v2.3.0`（`0.47.2`）| `rsl-rl-lib==3.0.1` | `tensordict==0.8.3` | `numpy==1.26.0` | `zarr==2.18.7` | `numcodecs==0.15.2` | `diffusers==0.43.0` | `accelerate==1.16.0` | `mujoco==4.1.0` | `tensorboard==2.20.0`
- **本地包**：`sugar_rl` 与 `sugar_il` 均为 **`pip install --no-deps -e`** 可编辑安装，后续 `git pull` 更新代码后**直接生效，无需重装**。
- **验证状态（RTX 4090 48GB）**：19/19 核心测试通过、7/7 MuJoCo Sim-to-Sim 测试通过（`MUJOCO_GL=egl`）、Isaac Sim 5.1 `Sugar-G129dof-CarryBox-Tracker-Rollout` Headless PhysX 步进冒烟通过（退出码 `0`）。

---

## 2. 第一步：上传历史训练产物至服务器（Windows 本地 PowerShell）

先从你的 Google Drive（`MyDrive/SuperMimic_SUGAR_Backup/outputs/CarryBox_sm_v3_palmgrasp_lafan_full/ckpts/`）将以下 3 个文件下载到 Windows 本地（例如 `D:\robot\rework\fusion\outputs\CarryBox_sm_v3_palmgrasp_lafan_full\ckpts\`；注意 `generator.ckpt` 本地已有，只需下载 `refiner.pt` 和 `tracker_stand_ft.pt`）：
- `refiner.pt`
- `tracker_stand_ft.pt`
- `generator.ckpt`

随后在 **Windows 本地 PowerShell** 中执行 `scp` 上传（按提示输入服务器密码）：

```powershell
# 作用：将 3 个必需的历史权重上传至服务器实验目录的 ckpts/ 下
# 关键参数：将 <SERVER_USER>@<SERVER_HOST> 替换为你的服务器登录地址
# 预期结果：3 个文件完整传输至 /home/airsea/YXM/fusion/outputs/CarryBox_sm_v3_palmgrasp_lafan_full/ckpts/
$ckptDir = "D:\robot\rework\fusion\outputs\CarryBox_sm_v3_palmgrasp_lafan_full\ckpts"
scp `
  "$ckptDir\refiner.pt" `
  "$ckptDir\tracker_stand_ft.pt" `
  "$ckptDir\generator.ckpt" `
  <SERVER_USER>@<SERVER_HOST>:/home/airsea/YXM/fusion/outputs/CarryBox_sm_v3_palmgrasp_lafan_full/ckpts/
```

*(可选：如果你希望以后 `ssh` / `scp` 免输密码，可在 Windows PowerShell 执行一次 `ssh-keygen -t ed25519` 生成公钥，然后用 `type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh <SERVER_USER>@<SERVER_HOST> "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"` 追加公钥。)*

---

## 3. 第二步：登录服务器并无缝衔接未完成步骤（Linux 服务器 SSH 终端）

登录服务器后，**务必先用 `nvidia-smi` 查看哪张 GPU 空闲**（避免误占同组其他同学正在满载训练的卡），并使用 `tmux` 后台会话防止 SSH 断连导致训练中断。

### 3.1 登录、检查上传文件、查询资源点并挑选空闲 GPU
```bash
# 作用：检查 3 个权重是否完整上传、只读查询 name_id=yexiaoming 资源点余额，并查看 8 张 RTX 4090 空闲显存
# 预期结果：看到 refiner.pt、tracker_stand_ft.pt、generator.ckpt 且均非空；确认 eligibility=eligible；记下空闲 GPU 编号（如 2）
ls -lh /home/airsea/YXM/fusion/outputs/CarryBox_sm_v3_palmgrasp_lafan_full/ckpts/
trainreg balance --name-id yexiaoming --json
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv
```

### 3.2 在 `tmux` 中经 `trainreg` 认证一键跑完 Stage 6.2 → Stage 6.4 → Stage 8B（推荐）
> 为什么需要顺带重跑 Stage 6.2 与 6.4？因为此前 Colab 的 Stage 6.4 只向 Google Drive 同步了基础 `il_dataset`，未同步 `raw_npz` 原始碎文件；而 Stage 8B 的 HER 重标定需要读取 `tracker/raw_npz`。在 4090 48GB + NVMe SSD 上重采仅需 **3~5 分钟**。
>
> **登记规范**：服务器所有训练命令必须通过 `trainreg run -- <原命令>` 包装启动，保持 `trainreg` 为父进程（禁止使用 `&`、`nohup`、`setsid`）。密钥仅在你自己的 SSH 终端提示 `Personal training key (hidden):` 时手动输入。

```bash
# 作用：创建防断连 tmux 会话，激活 yxm_fusion 并绑定空闲 GPU（示例为 2 号卡，请按 nvidia-smi 替换）
#       拉取最新代码后经 trainreg 认证一键串联执行 Stage 6.2 -> Stage 6.4 (使用 tracker_stand_ft.pt) -> Stage 8B (54D 高精度微调 80 轮)
# 预期结果：输入个人训练密钥并按 y 确认后开始运行，约 25~35 分钟后导出 ckpts/generator_54d_prec_ft.ckpt
tmux new -s yxm_stage8b

source /home/airsea/YXM/env.sh 2
cd /home/airsea/YXM/fusion
git pull origin v2-speed-opt

trainreg run -- bash scripts/server/resume_stage8b_54d_prec.sh
```

**常用 `tmux` 快捷键与重连命令**：
- 暂时离开（输入密钥并确认启动后保持在后台运行）：先按 `Ctrl + B`，松开后再按 `D`；
- 之后重新登录查看进度：`tmux attach -t yxm_stage8b`；
- 若需调整并行环境数（显存紧张时）：`trainreg run -- env ROLLOUT_ENVS=1024 bash scripts/server/resume_stage8b_54d_prec.sh`；
- 若中断过，每次重启都需重新认证：再次执行 `trainreg run -- bash scripts/server/resume_stage8b_54d_prec.sh`，脚本会自动跳过已生成的 `rl_dataset` / `raw_npz` / `il_dataset_her_54d_prec`，并从 `latest.ckpt` 自动断点续训。

### 3.3 实时查看 TensorBoard 训练曲线（可选）
1. 在 **Linux 服务器终端** 启动 TensorBoard：
   ```bash
   source /home/airsea/YXM/env.sh
   tensorboard --logdir /home/airsea/YXM/fusion/outputs/CarryBox_sm_v3_palmgrasp_lafan_full/logs --port 6006 --bind_all
   ```
2. 在 **Windows 本地 PowerShell** 新开窗口建立端口转发（若 6006 被占用可改用其他端口如 `16006`）：
   ```powershell
   ssh -N -L 6006:localhost:6006 <SERVER_USER>@<SERVER_HOST>
   ```
3. 本地浏览器打开 `http://localhost:6006` 即可实时查看 `train_loss` / `val_loss`。

---

## 4. 第三步：下载新权重回本地并做 MuJoCo 闭环验收（Windows 本地 PowerShell）

Stage 8B 完成后，在 **Windows 本地 PowerShell** 下载 `generator_54d_prec_ft.ckpt`：

```powershell
# 作用：将服务器刚训练导出的 54D+EMA 高精度 Generator 下载回本地 ckpts 目录
# 预期结果：本地出现 generator_54d_prec_ft.ckpt（约 67 MB）
scp <SERVER_USER>@<SERVER_HOST>:/home/airsea/YXM/fusion/outputs/CarryBox_sm_v3_palmgrasp_lafan_full/ckpts/generator_54d_prec_ft.ckpt `
  "D:\robot\rework\fusion\outputs\CarryBox_sm_v3_palmgrasp_lafan_full\ckpts\"
```

随后在本地运行 50 条轨迹基准评测与 3D 交互式可视化验收（确认同时使用新的 `tracker_stand_ft.pt` 与 `generator_54d_prec_ft.ckpt`）：

```powershell
# 作用：在本地 MuJoCo 中执行 50 轨迹 x 600 步全套闭环验收（常规 + 斜角 + 消融）
# 预期结果：日志打印 `use_proprio: False | ema: True`，验证静站抗踮脚与落箱精度提升
$env:PYTHONPATH="D:\robot\rework\fusion;D:\robot\rework\fusion\source\sugar_rl;D:\robot\rework\fusion\source\sugar_il"
D:\anaconda\envs\DRL_env\python.exe D:\robot\rework\fusion\scripts\sim2sim\eval_benchmarks.py `
  --suite all `
  --tracker_ckpt "D:\robot\rework\fusion\outputs\CarryBox_sm_v3_palmgrasp_lafan_full\ckpts\tracker_stand_ft.pt" `
  --generator_ckpt "D:\robot\rework\fusion\outputs\CarryBox_sm_v3_palmgrasp_lafan_full\ckpts\generator_54d_prec_ft.ckpt" `
  --motion_folder "D:\robot\rework\fusion\data\OmniCarryBox" `
  --n_clips 50 `
  --seeds 0 `
  --max_steps 600 `
  --out_json "D:\robot\rework\fusion\outputs\CarryBox_sm_v3_palmgrasp_lafan_full\logs\bench_stand_54d_prec.json"
```

```powershell
# 作用：打开本地 MuJoCo 交互式 3D 窗口，直观查看搬箱精度与放箱后原地站立稳定性
$env:PYTHONPATH="D:\robot\rework\fusion;D:\robot\rework\fusion\source\sugar_rl;D:\robot\rework\fusion\source\sugar_il"
D:\anaconda\envs\DRL_env\python.exe D:\robot\rework\fusion\scripts\sim2sim\run_sim2sim.py `
  --task CarryBox `
  --mode autonomous `
  --tracker_ckpt "D:\robot\rework\fusion\outputs\CarryBox_sm_v3_palmgrasp_lafan_full\ckpts\tracker_stand_ft.pt" `
  --generator_ckpt "D:\robot\rework\fusion\outputs\CarryBox_sm_v3_palmgrasp_lafan_full\ckpts\generator_54d_prec_ft.ckpt" `
  --motion_folder "D:\robot\rework\fusion\data\OmniCarryBox" `
  --motion_index 0
```

---

## 5. 日常开发迭代工作流（永远无需重装环境）

1. **Windows 本地改代码、跑单测并推 GitHub**：
   ```powershell
   cd D:\robot\rework\fusion
   git add <修改的源码文件>
   git commit -m "your commit message"
   git push origin v2-speed-opt
   ```
2. **服务器拉取代码并经 `trainreg` 认证启动训练**（切勿在服务器上直接改 tracked 源码，避免 `git pull` 冲突）：
   ```bash
   source /home/airsea/YXM/env.sh <空闲GPU号>
   cd /home/airsea/YXM/fusion
   git pull origin v2-speed-opt
   # 所有训练命令统一用 trainreg run -- 包装启动（详见项目根目录 AGENTS.md）：
   trainreg run -- python -u scripts/supermimic/train.py --task ...
   # 或：trainreg run -- python -u scripts/sugar_il/train.py --config-name ...
   # 或：trainreg run -- bash train_fusion.sh CarryBox sm_v3_palmgrasp_lafan_full
   ```
3. **如未来需要新增 Python 包**，务必带上硬约束文件 `-c /home/airsea/YXM/constraints.txt`，避免子依赖意外把 `torch==2.7.0+cu128` 升级到 `cu13` 或把 `numpy==1.26.0` 升到 `2.x`：
   ```bash
   uv pip install --python "$(which python)" -c /home/airsea/YXM/constraints.txt <新包名>
   ```

---

## 6. 附录：在新 Linux 服务器从零复现 `yxm_fusion`（无 Docker / 无 sudo）

若日后迁移到新的 Ubuntu 22.04 + CUDA 12.8 驱动服务器，按以下顺序一次性安装即可：

1. 创建独立 Python 3.11 环境（用 `conda-forge` 规避 Anaconda ToS）：
   ```bash
   conda create -y -n yxm_fusion -c conda-forge --override-channels python=3.11 pip ffmpeg unzip cmake ninja
   conda activate yxm_fusion
   python -m pip install --upgrade uv -i https://mirrors.aliyun.com/pypi/simple/
   ```
2. 安装精确 `torch==2.7.0+cu128`（国内高校推荐使用南京大学教育网镜像）：
   ```bash
   uv pip install --python "$(which python)" \
     "torch==2.7.0+cu128" "torchvision==0.22.0+cu128" \
     --index-url https://mirror.nju.edu.cn/pytorch/whl/cu128
   ```
3. 安装 `isaacsim[all,extscache]==5.1.0`、`setuptools<75` 与 `flatdict==4.0.1`：
   ```bash
   UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/ UV_INDEX_STRATEGY=unsafe-best-match \
     uv pip install --python "$(which python)" "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
   uv pip install --python "$(which python)" "setuptools<75" wheel -i https://mirrors.aliyun.com/pypi/simple/
   uv pip install --python "$(which python)" --no-build-isolation flatdict==4.0.1 -i https://mirrors.aliyun.com/pypi/simple/
   ```
4. 下载解压 `IsaacLab v2.3.0`，用硬约束 `constraints.txt`（锁定 `torch==2.7.0+cu128`、`torchvision==0.22.0+cu128`、`numpy==1.26.0`、`protobuf<6.0`）可编辑安装 5 个扩展包与 `sugar_il` 扩散策略依赖，最后执行 `pip install --no-deps --no-build-isolation -e source/sugar_rl -e source/sugar_il`。

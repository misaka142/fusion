# 【复现】SuperMimic×SUGAR - 人形机器人全身移动操作融合工程全流程指南 - v3.0

> **飞书知识库归档元数据**
> | 属性 | 归档信息 |
> | :--- | :--- |
> | **文档标题** | `【复现】SuperMimic×SUGAR - 人形机器人全身移动操作融合工程全流程指南 - v3.0` |
> | **归属知识库分区** | **专项小组知识库**（课题方向：人形机器人全身移动操作 / 强化学习与模仿学习） |
> | **权限配置** | 组内成员：上传、编辑、查看；组外成员：默认仅查看（促进交流并防止误删） |
> | **接收内容类别** | **论文复现 / 代码教程**（完整包含：环境依赖 + 代码框架解析 + 端到端运行步骤 + 实测结果 + FAQ 附录） |
> | **文档规范声明** | 本文按单篇完整全流程撰写（不拆分为碎片短文）；所有参数、维度、消融数据均来自仓库真实代码与实测日志；配图已压缩至 `80~362 KB`，大体积演示视频仅提供云盘外链索引。 |

> **事实与源码边界声明（阅读必知）**
> 1. **SUGAR 官方源码基础**：本工程中的全身人-物交互任务环境（`source/sugar_rl/sugar_rl/tasks/`）、机器人/物体资产与高层扩散规划器（`source/sugar_il/`）来自 **SUGAR** 官方开源代码。
> 2. **SuperMimic 非官方重构声明**：**SuperMimic 原论文官方代码尚未开源**。本工程中的 `source/sugar_rl/sugar_rl/supermimic/` 为依据论文方法（可微联合世界模型 + 32 步 BPTT + 双头悲观 Critic）结合全身人-物交互场景自主重构的**非官方融合实现**。
> 3. **当前验证边界**：本地 Windows 已完成 15 项核心算法单元测试、6 项 MuJoCo Sim-to-Sim 端到端测试及基于 `CarryBox_sm_v3_palmgrasp_lafan_full` 权重的 Phase 0 / Phase I 消融与 6 角度斜角实测；完整 5001 轮 Isaac Sim 5.1.0 长周期训练及后续 Phase II / Phase III 增量微调需按标准工作流在 **Google Colab GPU** 上完成并验收。

---

## 1. 背景 / 目标 (TL;DR)

**一句话总结**：本项目将基于**可微人-物联合世界模型（World Model + 32-step BPTT）**的 **SuperMimic** 算法移植到 **SUGAR** 全身移动操作框架中，同时替换原版 SUGAR 中样本效率低、手-物接触难试错的无模型策略（Stage 1 `Refiner` 的 PPO 与 Stage 2 `Tracker` 的 BCPPO），并与原版 Stage 3 扩散指令生成器 `Generator`（`sugar_il`）及本地零依赖 **MuJoCo Sim-to-Sim** 部署器保持 100% 数据契约兼容，实现 **Unitree G1（29-DoF）** 在 6 类全身人-物交互任务上的端到端训练与本地闭环验证。

### 1.1 为什么要用 SuperMimic 升级 SUGAR？（第一性原理剖析）

从第一性原理看，教 29 自由度人形机器人自主搬箱子面临三个本质壁垒：
1. **参考动作的物理残缺**：人类 MoCap / 拼接轨迹存在脚底打滑、穿模或起升过冲（如 DiPLO 起升段在 `0.54 s` 内猛提至直立，在 SUGAR 软 PD 下极易仰翻）。
2. **特权训练与盲视部署的矛盾**：全知阶段可偷看未来 8 帧参考轨迹（`890D`），但真实部署没有未来参考，只能依赖当前单帧指令与过去 5 帧本体历史（`510D`）。
3. **无模型 RL 的黑盒试错瓶颈**：原版 SUGAR 使用的 PPO / BCPPO 属于零阶梯度方法，把仿真器当作黑盒。机器人抓空或摔倒时，策略无法直接求导得知“手腕或脚踝应当向哪个方向微调多少度”。

**SuperMimic 的核心突破**：在策略与物理环境之间学一个可微的 **`JointWorldModel`（123D SE(2) 状态特征 + `delta_rms` 按维度反归一化）**，在想象空间连续展开未来 **32 步（0.64 s）**，直接通过微积分链式法则将第 32 步的接触与跟踪损失一阶反向传播（BPTT）回第 0 步策略参数，实现解析梯度的全身协同精炼。

![SuperMimic × SUGAR 融合架构与三频闭环控制全景图](./assets/fig0_architecture_overview.png)

### 1.2 支持的 6 大全身移动操作任务

| 任务名 | 任务目标描述 | 操作对象 | 高层是否含目标位姿 (`use_target`) |
| :--- | :--- | :--- | :---: |
| **`CarryBox`**（核心精调主线） | 行走接近、弯腰双掌抱起箱子并搬运至绿色目标框放下 | 正四棱柱纸箱（`0.310 × 0.310 × 0.340 m`, `0.6 kg`） | `True` |
| **`PushBox`** | 双手推大箱子移动至指定目标点（禁止脚踢） | 大箱体（`0.75 kg`） | `True` |
| **`KickBox`** | 保持全身动态平衡，用脚将箱子踢出 | 大箱体 | `False` |
| **`PickBottle`** | 弯腰下蹲并稳稳捡起地面水瓶 | 水瓶 | `False` |
| **`StandBottle`** | 将横躺在地面的水瓶扶正立稳 | 水瓶 | `False` |
| **`SitChair`** | 向后转身对准身后椅子并稳稳坐下 | 椅子（`3.0 kg`） | `False` |

---

## 2. 关键词

`SuperMimic` · `SUGAR` · `Unitree G1 (29-DoF)` · `Whole-Body Loco-Manipulation` · `Model-Based RL` · `World Model BPTT` · `SE(2) Invariance` · `Diffusion Policy (sugar_il)` · `Isaac Sim 5.1.0 / Isaac Lab v2.3.0` · `MuJoCo Sim-to-Sim` · `Google Colab`

---

## 3. 前置准备（系统环境、依赖包、硬件要求）

本项目严格采用 **“本地 Windows 编写与调试 → 推送 GitHub → Google Colab 云端训练（Google Drive 持久化）→ 下载权重回本地 MuJoCo 验证”** 标准研发工作流（所有操作均在本地 PowerShell 与 Colab Notebook / 终端内完成）。

### 3.1 硬件要求与两端分工

| 运行端 | 典型硬件配置 | 核心职责 | 持久化与传输方式 |
| :--- | :--- | :--- | :--- |
| **本地开发端（Windows）** | NVIDIA RTX 3050 Ti 及以上 GPU（支持 CPU 回退），16 GB+ RAM | 源码编写、数据集清洗转换、15+6 项单元测试、500 Hz MuJoCo Sim-to-Sim 闭环验证与消融评测 | 代码通过 Git 推送 GitHub；大体积 `data/` 与 `ckpts/` 通过 Google Drive 同步，不入 Git |
| **云端训练端（Google Colab）** | NVIDIA A100（40GB / 80GB）或 L4 GPU，Linux 环境 | Stage 1~5 串联训练（4096~8192 并行 Isaac Sim 环境）、Rollout 过滤与扩散生成器训练 | 自动挂载 `MyDrive/SuperMimic_SUGAR_Backup`，断连后支持 `--auto_resume` 续训 |

### 3.2 软件环境与依赖清单（Requirements）

#### （1）本地 Windows 验证环境（已实测）

当前本地验证使用既有 Conda 环境（`D:\anaconda\envs\DRL_env\python.exe`），实测版本如下：
- **OS / Python**：Windows 11 / `Python 3.12.9`
- **深度学习与仿真核心包**：`torch==2.7.1+cu126`、`mujoco==4.0.1`、`numpy==2.2.4`
- **数据处理与可视化**：`scipy`、`zarr`、`numba`、`hydra-core`、`omegaconf`、`diffusers`、`accelerate`、`einops`、`timm`、`trimesh`、`imageio[ffmpeg]`、`matplotlib`、`opencv-python`

> **环境保护准则**：未经确认不得在本地既有的 `DRL_env` 环境中执行会覆盖核心包版本的 `pip install -e` 或降级操作；在本地运行脚本时优先使用显式路径调用 `& "D:\anaconda\envs\DRL_env\python.exe"`。

#### （2）Google Colab 训练环境（由 `SuperMimic_SUGAR_Repro.ipynb` Step 2 自动构建）

Colab 端通过 `uv` 创建隔离的 Python 3.11 虚拟环境 `/content/.venv_fusion`，核心依赖如下：
- **系统依赖（`apt-get`）**：`libegl1`、`libgl1`、`libglu1-mesa`、`libvulkan1`、`libosmesa6-dev`、`libgomp1`、`ffmpeg`、`rsync`、`unzip`
- **仿真基座**：`torch==2.7.0` + `torchvision==0.22.0`（`cu128`）、`isaacsim[all,extscache]==5.1.0`、`IsaacLab v2.3.0`（含 `rsl_rl`、`flatdict==4.0.1`、`setuptools<75`）
- **`sugar_rl` 核心依赖**（见 `source/sugar_rl/pyproject.toml`）：`argcomplete`、`prettytable`、`numpy==1.26.0`（注意与 `pyproject.toml` 对齐）、`psutil`
- **`sugar_il` 核心依赖**（见 `source/sugar_il/pyproject.toml` / Colab `uv` 安装）：`diffusers==0.32.1`、`accelerate==1.2.1`、`xformers==0.0.29.post1`、`timm==1.0.12`、`zarr==2.12.0`（Colab `uv` 安装 `zarr>=2.16,<3.0`）、`numcodecs`、`hydra-core`、`omegaconf`、`einops`、`dill`、`tensordict>=0.7,<0.9`、`tensorboard`

---

## 4. 核心步骤 / 实施细节

### 4.1 代码框架与核心模块解析

#### （1）工程核心目录树

```text
fusion/
├── SuperMimic_SUGAR_Repro.ipynb           # Google Colab 端到端复现、TensorBoard 与微调 Notebook
├── train_fusion.sh                        # Stage 1~5 Linux/Colab 一键串联训练脚本
├── inference_fusion.sh                    # Stage 6 云端 Isaac Sim 闭环推理录屏脚本
├── COLAB_LOG_AND_VIDEO_GUIDE.md           # Colab 日志导出与 MP4 渲染手册
├── REFINER_DIAGNOSIS_AND_FIX_PLAN.md      # Refiner v2 根治方案说明
├── SIM2SIM_DIAGNOSIS_AND_FINETUNE_PLAN.md # 闭环五大问题诊断与渐进修复方案书
├── tests/
│   ├── test_supermimic_fusion.py          # 15 项纯 PyTorch GPU/CPU 算法回归测试
│   └── test_mujoco_sim2sim.py             # 6 项全任务 MuJoCo Sim-to-Sim 端到端测试
├── scripts/
│   ├── supermimic/{train.py, play.py}     # SuperMimic Refiner / Tracker 训练与 Rollout CLI
│   ├── sugar_rl/                          # DiPLO+LAFAN1 清洗拼接、Rollout 过滤与 Zarr 打包脚本
│   ├── sugar_il/train.py                  # Stage 5 扩散生成器训练入口
│   └── sim2sim/                           # 零 IsaacLab 依赖的本地 MuJoCo 部署与评测工具
│       ├── run_sim2sim.py                 # 本地 3D 交互/录屏推理主入口
│       ├── policy_runner.py               # 10Hz Generator + 50Hz Tracker + 500Hz PD 多频运行器
│       ├── scene_builder.py               # 6 大任务 MJCF 场景动态构建器
│       └── eval_benchmarks.py             # 固定随机种子量化消融与斜角评测套件
└── source/
    ├── sugar_rl/sugar_rl/
    │   ├── supermimic/                    # 核心融合算法包（7 大模块）
    │   └── tasks/locomanip/               # SUGAR 官方人-物交互任务、奖励与指令环境
    └── sugar_il/                          # SUGAR 官方 12 层 Transformer 扩散生成器
```

#### （2）`sugar_rl.supermimic` 七大核心模块职责

| 模块路径 | 核心类 / 算子 | 职责与关键工程设计 |
| :--- | :--- | :--- |
| `supermimic/rotations.py` | `axis_angle_to_quat`, `mat_mul`, `rotmat_error_magnitude` | 零角梯度安全四元数变换（`sin(x)/x` 泰勒截断防 `NaN`）、矩阵化旋转运算，支持 `torch.compile` 零断点融合 |
| `supermimic/urdf_kinematics.py` | `FastTreeKinematics` | 纯 PyTorch 11 层深度向量化正向运动学（FK），支持 URDF/MJCF 解析与原地/质心速度双向转换，可求导且可设 `scale_grad` |
| `supermimic/hoi_task.py` | `SugarHOITask` | 统一 `84D` 联合状态、`123D SE(2)` 世界模型特征、`82D` 状态增量、`890D/510D` 零失配观测及全 6 任务可微软终止与分析奖励 |
| `supermimic/networks.py` | `JointWorldModel`, `SuperMimicPolicy`, `SuperMimicCritic` | `1024×3` + `delta_rms` 输出反归一化世界模型（内部 CUDA `bfloat16` AMP）、含上下肢 `residual_mask` 解耦的 Actor、双头悲观 Critic |
| `supermimic/replay.py` | `HOIReplayBuffer` | 零 CPU-GPU 同步环形缓冲，支持 `frontier_frac=0.40` 前沿边界采样与预缓存窗口索引 |
| `supermimic/env_bridge.py` | `SugarEnvBridge`, `MotionReferenceAdapter` | 桥接 IsaacLab 仿真环境与可微任务层，启动时自动校验 `890D` 18 项特权观测切片对齐，预缓存参考 `o2b` 与重投影重力 |
| `supermimic/trainer.py` | `SuperMimicTrainer` | 交替执行世界模型多步窗口监督（`_wm_window_loss_core`）与 32 步确定性想象展开 BPTT（`_img_step_core`），支持 `AdamW(fused=True)` 与退火教师 BC |

#### （3）全链路张量维度与控制频率契约

```mermaid
flowchart LR
    G["Generator (10 Hz预测/2.5 Hz刷新)<br/>54D输入: obj_b(9)+target_b(9)+last_cmd(36)<br/>12层Transformer + 16步DDIM"] -->|"8步×36D插值为36帧×36D"| T["Tracker (50 Hz)<br/>510D输入: cmd_36(36)+5帧历史(465)+obj_b(9)<br/>SuperMimic Actor + q_ref残差"]
    T -->|"29D目标关节角 q_target"| PD["隐式 PD 执行器 (500 Hz)<br/>decimation = 10"]
    PD --> Sim["Isaac Sim / MuJoCo 刚体动力学"]
    Sim -->|"50 Hz 本体历史 + obj_b"| T
    Sim -->|"10 Hz 仅反馈 obj_b + target_b"| G
    G -.->|"每步推入 FIFO，读取 t-5 帧"| G
```

> **核心关键升级（v2 → v3）**：
> - **数据端**：`convert_diplo_to_sugar.py` 通过 `stretch_pickup_window(..., stretch_factor=1.65)` 对抓箱起升窗口施加 `C1` 平滑时间拉伸，将峰值惯性力降至原版 `CarryBox` 同量级，并通过 MuJoCo 双足零滑移门禁与 14-DoF 掌心托抱 IK。
> - **世界模型端**：`state_features` 从 `108D` 扩至 `123D`（拼入 `torso_link`、左右 `elbow_link`、`wrist_yaw_link` 在箱体局部系的 15 维防碰撞坐标），配合 `delta_rms` 消除速度低通颤振。
> - **部署对齐端**：修复 `policy_runner.py` 与 `commands.py` 中 `Generator` 的 `last_command` 喂入滞后（训练端是 `t-5` 帧，原推理误喂 `t-1` 帧），并叠加 $K=4$ 短窗 Cross-Fade 与 `CarryBox` 强制绑定 `data/OmniCarryBox/box_spec.json`（禁止静默回退 `small_box`）。

---

### 4.2 本地验证与数据集准备（Windows 本地 PowerShell）

#### 步骤 1：运行 15 项 SuperMimic 核心算法回归测试（无需 Isaac Sim）

```powershell
cd D:\robot\rework\fusion
& "D:\anaconda\envs\DRL_env\python.exe" tests\test_supermimic_fusion.py
```
- **作用**：在本地 GPU/CPU 验证四元数零角梯度、11 层 URDF FK 与 `scale_grad`、890/510D 观测与奖励、123D SE(2) 不变性、`delta_rms` 往返一致性、上下肢残差掩码、前沿采样、`OmniCarryBox` 凸包、起升平滑与零 Dynamo Graph Break 等价性。
- **关键参数含义**：直接运行测试入口（自动优先选择 `cuda`，本地实测使用 RTX 3050 Ti）。
- **预期结果**：依次打印 `[PASS] Test 1` ~ `[PASS] Test 15`，末尾输出 `ALL 15 SUPERMIMIC x SUGAR TESTS PASSED SUCCESSFULLY!`。

#### 步骤 2：运行 6 项 MuJoCo Sim-to-Sim 端到端测试

```powershell
cd D:\robot\rework\fusion
& "D:\anaconda\envs\DRL_env\python.exe" tests\test_mujoco_sim2sim.py
```
- **作用**：验证全 6 任务 MJCF 场景编译、双格式权重加载、`510D` 观测同构对齐、500 Hz 隐式 PD 站立稳定、无头闭环 MP4 录屏以及本地 `data/OmniCarryBox` 轨迹质心/防滑移/网格居中校验。
- **关键参数含义**：无须外部权重，内部使用临时目录自动构造测试场景与假权重。
- **预期结果**：末尾输出 `ALL 6 MUJOCO SIM-TO-SIM END-TO-END TESTS PASSED SUCCESSFULLY!`。

#### 步骤 3：（按需重建数据集时）生成平滑起升版 `data/OmniCarryBox`

```powershell
cd D:\robot\rework\fusion
& "D:\anaconda\envs\DRL_env\python.exe" scripts\sugar_rl\convert_diplo_to_sugar.py --pickup_stretch 1.65 --blend_frames 22
```
- **作用**：从 `data_diplo_raw` 与 `data_lafan1_raw` 筛选纯 MuJoCo 模拟区间，执行双足焊死弯腰、14-DoF 掌心托抱 IK、`1.65×` 起升平滑拉伸、$D_4$ 对称扩增与 `LAFAN1` 行走拼接，输出 177 条参考轨迹至 `data/OmniCarryBox`。
- **关键参数含义**：`--pickup_stretch` 控制起升时间拉伸倍数（默认 `1.65`）；`--blend_frames` 控制步态衔接窗长（默认 `22`）。
- **预期结果**：通过全部 MuJoCo 物理门禁，产出 `data/OmniCarryBox/data_000..data_176`、`obj_aligned.usda`、`box_spec.json` 与 `manifest.json`（注意：`data/` 与 `outputs/` 已在 `.gitignore` 中排除，请打压缩包传至 Google Drive，勿提交 GitHub）。

---

### 4.3 云端 5 阶段训练流水线（Google Colab Notebook / `%%bash`）

在 Google Colab 中打开 `SuperMimic_SUGAR_Repro.ipynb`，按序运行 Step 0~5 完成环境构建、Drive 挂载与数据集解压后，可执行 Stage 6.1~6.5（或在 Colab 终端/单元格通过 `%%bash` 运行）。

#### 方式 A：一键串联执行 Stage 1 ~ Stage 5 全流水线（Colab `%%bash`）

```bash
%%bash
cd /content/fusion
export PYTHONPATH="/content/fusion:/content/fusion/source/sugar_rl:/content/fusion/source/sugar_il:${PYTHONPATH}"
bash train_fusion.sh CarryBox sm_v3_palmgrasp_lafan_full 5001 6144 2048 1001
```
- **作用**：自动串联 `Stage 1 Refiner 训练` → `Stage 2 Refiner Rollout 物理过滤` → `Stage 3 Tracker 蒸馏训练` → `Stage 4 Tracker Rollout 与 Zarr 打包` → `Stage 5 Diffusion Generator 训练`，并内置 Isaac Sim 退出码 `139` 容错与产物检查。
- **关键参数含义**（位置参数 1~6）：
  1. `TASK_NAME=CarryBox`：目标任务名；
  2. `EXP_NAME=sm_v3_palmgrasp_lafan_full`：实验目录标识（产物位于 `outputs/${TASK_NAME}_${EXP_NAME}`）；
  3. `RL_ITERS=5001`：Refiner 与 Tracker 迭代轮数；
  4. `NUM_ENVS=6144`：并行仿真环境数（A100-40GB 推荐 `6144`，A100-80GB 可设 `8192`）；
  5. `ROLLOUT_ENVS=2048`：Rollout 采样并行环境数；
  6. `IL_EPOCHS=1001`：Stage 5 扩散生成器训练轮数（快速验证可设 `150`~`300`）。
- **预期结果**：各阶段产物自动同步至 `outputs/CarryBox_sm_v3_palmgrasp_lafan_full/ckpts/`，最终导出 `refiner.pt`、`tracker.pt` 与 `generator.ckpt`。

#### 方式 B：单阶段独立执行参考（以 Stage 1 Refiner 为例，支持断点续训）

```bash
%%bash
cd /content/fusion
/content/.venv_fusion/bin/python -u scripts/supermimic/train.py \
    --task Sugar-G129dof-CarryBox-Refiner \
    --num_envs 6144 \
    --wm_batch_size 3072 \
    --policy_batch_size 2048 \
    --log_dir outputs/CarryBox_sm_v3_palmgrasp_lafan_full/logs/refiner \
    --max_iterations 5001 \
    --motion_folder data/OmniCarryBox \
    --compile \
    --compile_mode default \
    --auto_resume \
    --headless
```
- **作用**：单独启动或断点续训 Stage 1 `Refiner`（使用 `123D SE(2)` 世界模型 + 确定性 32 步 BPTT）。
- **关键参数含义**：`--compile --compile_mode default` 开启零断点 Triton 算子融合；`--auto_resume` 在 Colab 断连重启后自动从最新 `model_latest.pt` 接续训练；`--wm_batch_size` / `--policy_batch_size` 分别为世界模型与 32 步想象展开批大小。
- **预期结果**：启动时通过 18 项 `890D` 特权观测对齐校验，训练至 `5000` 轮生成 `model_5000.pt`。

---

### 4.4 本地 MuJoCo Sim-to-Sim 闭环部署与评测（Windows 本地 PowerShell）

从 Google Drive 将云端训练产出的 `tracker.pt` 与 `generator.ckpt` 下载到本地 `D:\robot\rework\fusion\outputs\<EXP>\ckpts\` 后，即可脱离 Isaac Sim 在本地 500 Hz MuJoCo 中交互运行与评测。

#### （1）模式一：单 `Tracker` 参考轨迹回放验证（`--mode replay`）

```powershell
cd D:\robot\rework\fusion
& "D:\anaconda\envs\DRL_env\python.exe" scripts\sim2sim\run_sim2sim.py `
    --task CarryBox `
    --mode replay `
    --tracker_ckpt "outputs\CarryBox_sm_v3_palmgrasp_lafan_full\ckpts\tracker.pt" `
    --motion_folder "data\OmniCarryBox" `
    --clip_index 0 `
    --device cuda
```
- **作用**：剥离高层扩散规划器，单独测试中层 `510D Tracker` 跟踪参考指令及底层 500 Hz PD 参数对齐情况。
- **关键参数含义**：`--mode replay` 喂入参考数据集 `cmd_36`；`--clip_index` 指定测试的轨迹序号。
- **预期结果**：弹出 `mujoco.viewer` 3D 窗口，机器人按参考动作行走、弯腰抱箱并平稳站立。

#### （2）模式二：10 Hz `Generator` + 50 Hz `Tracker` 全自主闭环与斜角测试（`--mode autonomous`）

```powershell
cd D:\robot\rework\fusion
& "D:\anaconda\envs\DRL_env\python.exe" scripts\sim2sim\run_sim2sim.py `
    --task CarryBox `
    --mode autonomous `
    --tracker_ckpt "outputs\CarryBox_sm_v3_palmgrasp_lafan_full\ckpts\tracker.pt" `
    --generator_ckpt "outputs\CarryBox_sm_v3_palmgrasp_lafan_full\ckpts\generator.ckpt" `
    --motion_folder "data\OmniCarryBox" `
    --obj_pos 1.15 0.00 0.17 `
    --obj_quat 0.9239 0.0 0.0 0.3827 `
    --target_pos 1.85 0.00 0.17 `
    --device cuda
```
- **作用**：启动全自主闭环控制，在给定初始箱体位姿（此处示例为绕 Z 轴旋转 $45^\circ$ 偏航角、距离 `1.15 m`）与目标落点下完成搬箱。
- **关键参数含义**：`--obj_quat 0.9239 0.0 0.0 0.3827` 对应 `45°` 旋转四元数 `[w, x, y, z]`；如需无窗口后台录屏，追加 `--headless --steps 500 --record_mp4 out.mp4`。
- **交互窗口技巧**：按 `R` 键一键重置环境；按 `Space` 暂停/继续；鼠标左键双击绿色半透明目标虚影（`target_vis`）后按住 `Ctrl + 鼠标右键拖拽` 可实时改变目标位置，检验在线变轨能力；双击躯干或箱体按住 `Ctrl + 右键拖拽` 可施加外力扰动测试抗扰性。

#### （3）模式三：固化多随机种子批量消融评测（`eval_benchmarks.py`）

```powershell
cd D:\robot\rework\fusion
& "D:\anaconda\envs\DRL_env\python.exe" scripts\sim2sim\eval_benchmarks.py `
    --suite ablation `
    --tracker_ckpt "outputs\CarryBox_sm_v3_palmgrasp_lafan_full\ckpts\tracker.pt" `
    --generator_ckpt "outputs\CarryBox_sm_v3_palmgrasp_lafan_full\ckpts\generator.ckpt" `
    --motion_folder "data\OmniCarryBox" `
    --seeds 0 1 2 `
    --out_json "outputs\CarryBox_sm_v3_palmgrasp_lafan_full\logs\ablation_phase0_1.json"
```
- **作用**：在固化 Clip 与随机种子下自动对比 `Baseline (t-1)`、`Phase 0 (t-5 对齐)`、`Phase I (t-5 + CrossFade + Latch)` 三套推理配置，输出结构化 JSON 指标（另有 `--suite oblique` 用于 6 角度斜角测试）。
- **预期结果**：在 `--out_json` 路径生成包含 `summary` 与逐回合 `episodes` 明细的评测报告。

---

## 5. 效果展示（运行结果）

### 5.1 本地测试套件与实拍动作关键帧

- **本地算法单测（`tests/test_supermimic_fusion.py`）**：15/15 全部通过（覆盖 `rotations`、`FastTreeKinematics`、`890D/510D/123D` 观测特征、`delta_rms`、`residual_mask`、前沿采样、`OmniCarryBox` 门禁与 `--compile` 零图断点）。
- **本地 MuJoCo Sim-to-Sim 端到端测试（`tests/test_mujoco_sim2sim.py`）**：6/6 全部通过（全 6 任务场景编译、观测 `1e-7` 级对齐、500 Hz PD 站立、无头 MP4 录屏及 `OmniCarryBox` 质心/防滑移校验）。

下图为从仓库实测输出视频 `outputs/OmniCarryBox_v3_replay_showcase.mp4` 中抽取的 5 阶段连续动作关键帧，完整展示了 G1 机器人行进接近、双足站稳弯腰、双掌抱起箱子、持箱稳态行走直至到达目标框稳放的全过程：

![CarryBox 真实仿真序列关键帧](./assets/fig1_sim2sim_keyframes.png)

下图展示了对原始参考数据集进行“纯物理区间筛选 + 双足焊死弯腰 + `1.65×` 起升平滑拉伸”改造前后的实拍对比，明显消除了起升过冲仰翻与步态衔接脚滑：

![参考轨迹清洗与起升平滑改造前后对比](./assets/fig2_dataset_before_after.png)

### 5.2 Phase 0 / Phase I 本地 MuJoCo 500 Hz 消融实测结果

基于 `outputs/CarryBox_sm_v3_palmgrasp_lafan_full/logs/ablation_phase0_1.json`（6 个代表性 Clip：`data_000, data_035, data_070, data_106, data_141, data_176` × 3 个随机种子 `seeds=[0,1,2]` = **18 Runs/组**）实测数据汇总如下：

![Phase 0 / Phase I 本地 MuJoCo 500Hz 消融实测对比](./assets/fig3_ablation_phase0_1.png)

| 实验组配置 | 不跌倒率 | 成功抱起率 | P1 块切换边界跳变 (rad) | 块内单步均值 (rad) | 边界 / 块内比 | P2 锁存前水平误差中位数 (m) | P5 持箱俯仰角速度 RMS (rad/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Baseline_t-1`**（原 `t-1` 时序错位） | 77.8% | 83.3% | `0.4214` | `0.0879` | `4.80×` | `0.1622` | `1.2247` |
| **`Phase0_t-5`**（仅修复为读取 `t-5` 帧） | 77.8% | 77.8% | `0.1969`（**-53.3%**） | `0.0888` | `2.22×` | `0.1395` | `1.0847` |
| **`PhaseI_t-5_CrossFade_Latch`**（叠加 $K=4$ Cross-Fade） | 77.8% | 83.3% | **`0.0911`**（**-78.4%**） | `0.0903` | **`1.01×`** | **`0.1334`** | **`1.0341`** |

> **实测结论与诚实边界**：仅通过零训练的 `t-5` 时序对齐与 4 帧 Cross-Fade，每 0.4 s 块切换处的关节指令跳变即从块内步长的 `4.80×` 降至 **`1.01×`**（与块内自然过渡几乎无异），持箱俯仰抖动降低 **15.6%**。但表中 `P3` 裸跑放后中位关节速度仍处于 `5.28 ~ 6.15 rad/s`（需依赖到位稳态锁存压低，或进一步在 Colab 运行 Phase II 离线 HER 重标定 + 尾段速度清零微调以从训练分布根治）。

### 5.3 Phase I 六角度斜角搬箱实测结果

基于 `outputs/CarryBox_sm_v3_palmgrasp_lafan_full/logs/oblique_phase1.json`（`yaw ∈ {0°, 15°, 30°, 45°, 90°, 135°}` × `3 seeds` = **18 Runs**）实测数据如下：

![Phase I 六角度斜角搬箱实测分析](./assets/fig4_oblique_angle_eval.png)

| 箱体偏航角 | 样本数 | 全程不跌倒率 | 成功抱起率 | P1 块边界跳变 (rad) | P2 锁存前放箱误差中位数 (m) | P5 持箱俯仰 RMS (rad/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0°`** | 3 | 100% | 100% | `0.0903` | `0.2388` | `1.2135` |
| **`15°`** | 3 | 100% | 100% | `0.0906` | `0.2593` | `1.2263` |
| **`30°`** | 3 | 100% | 100% | `0.1012` | `0.5747` | `1.4619` |
| **`45°`** | 3 | 100% | 100% | `0.0962` | `0.6403` | `1.2640` |
| **`90°`** | 3 | 66.7% | 66.7% | `0.0885` | `0.3844` | `1.2567` |
| **`135°`** | 3 | 66.7% | 100% | `0.1025` | `0.6522` | `1.4474` |
| **总体汇总** | **18** | **88.9%** | **94.4%** | **`0.0948`** | **`0.4404`** | **`1.2633`** |

> **结果剖析**：在修正初值与箱体真实尺寸（`0.310 m`）后，当前基线模型在 `0°~135°` 整体成功抱起率达到 **94.4%**、边界跳变稳定在 **`0.095 rad`**；但在 `30° / 45° / 135°` 大斜角下，放箱水平误差中位数偏高（`0.575 ~ 0.652 m`），原因为 `OmniCarryBox` 训练集由直线法线接近生成、缺乏 S 形绕行对正数据，后续需按 `SIM2SIM_DIAGNOSIS_AND_FINETUNE_PLAN.md` 在 Colab 执行 Phase II（HER + `zero_pad_vel`）与 Phase III（S 形绕行增广微调）进一步收敛放置精度。

### 5.4 高清演示视频索引（云盘外链挂载，严守文档体积规范）

为遵守飞书文档禁止上传单个超大视频文件的规范，本地及 Colab 生成的完整演示 MP4 统一存放于实验室云盘 / Google Drive，仅在此挂载索引路径：
- `CarryBox` v3 回放演示（`1280×720`, `50 fps`, `28.4 s`, `7.2 MB`）：`outputs/OmniCarryBox_v3_replay_showcase.mp4` → *（上传飞书时替换为 Google Drive / 飞书云盘共享链接）*
- 数据清洗与起升改造前后对比（`1296×720`, `50 fps`, `31.6 s`, `9.6 MB`）：`outputs/raw_dataset_replay/CarryBox_Before_vs_After_RouteA.mp4` → *（替换为云盘共享链接）*

---

## 6. 参考资料

1. **SUGAR 原论文与开源代码**：*Synthesize Whole-Body Loco-Manipulation via Decoupled Tracking and Generation*（`source/sugar_rl`、`source/sugar_il` 任务定义、资产与扩散框架基础）。
2. **SuperMimic 方法参考**：基于可微学习世界模型与多步想象 BPTT 的全身控制方法（本工程 `source/sugar_rl/sugar_rl/supermimic/` 非官方重构实现依据）。
3. **仓库核心进阶文档**：
   - 工程总览与操作入口：[README.md](file:///D:/robot/rework/fusion/README.md)
   - 零基础源码精讲与面试指南：[FUSION_LEARNING_GUIDE.md](file:///D:/robot/rework/fusion/FUSION_LEARNING_GUIDE.md)
   - Colab 云端一键复现 Notebook：[SuperMimic_SUGAR_Repro.ipynb](file:///D:/robot/rework/fusion/SuperMimic_SUGAR_Repro.ipynb)
   - Refiner v2 根治技术说明：[REFINER_DIAGNOSIS_AND_FIX_PLAN.md](file:///D:/robot/rework/fusion/REFINER_DIAGNOSIS_AND_FIX_PLAN.md)
   - 闭环五大问题诊断与微调规划：[SIM2SIM_DIAGNOSIS_AND_FINETUNE_PLAN.md](file:///D:/robot/rework/fusion/SIM2SIM_DIAGNOSIS_AND_FINETUNE_PLAN.md)
   - 本地 MuJoCo Sim-to-Sim 详尽手册：[sim2sim/README.md](file:///D:/robot/rework/fusion/sim2sim/README.md)
   - Colab 日志导出与视频渲染指南：[COLAB_LOG_AND_VIDEO_GUIDE.md](file:///D:/robot/rework/fusion/COLAB_LOG_AND_VIDEO_GUIDE.md)

---

## 7. 常见问题（FAQ 附录）

### Q1：Google Colab 中 Isaac Sim 训练阶段已经保存权重，为什么进程退出码是 `139`（Segmentation Fault）？
- **原因**：Omniverse / Isaac Sim C++ 仿真管线在 Python 进程正常结束析构阶段偶发返回码 `139`，属于析构期非致命信号。
- **解决**：不要用 `|| true` 掩盖所有错误；`train_fusion.sh` 中的 `run_isaac_stage` 与 Notebook 中的 `run_training_stage(..., allow_isaac_139=True, expected_output=...)` 均会在捕获 `139` 时检查目标检查点/产物文件是否真实落盘，仅在产物完整时放行。

### Q2：为什么自主闭环行走时每 0.4 秒（20 步）出现一次规律性顿挫或边界指令跳变？
- **原因**：训练端 `process_tracker_rollout.py` 以 `stride = 5`（10 Hz）构造 `last_action[k] = action[k - 1]`，即训练时 `Generator` 看到的 `last_action` 是 **$t - 5$ 帧**的指令；而早期推理端误喂入了刚刚执行完的 **$t - 1$ 帧**指令，导致相位超前 4 帧（`80 ms`），在块切换边界引发 `0.42 rad`（`4.8×` 块内步长）阶跃。
- **解决**：更新至最新 `policy_runner.py` 与 `commands.py`（维护长度为 `5` 的 FIFO `cmd_exec_hist` 并读取 `cmd_exec_hist[0]` 即 $t-5$ 帧），并开启 $K=4$ 帧 Cross-Fade，可将边界跳变降至 **`0.091 rad`**（`1.01×`）。

### Q3：为什么不传 `--motion_folder` 运行 `CarryBox` 时机器人抓不稳或箱子尺寸异常？
- **原因**：早期 `scene_builder.py` 在未传入 `--motion_folder` 时会静默回退到旧资产 `descriptions/objects/small_box`（尺寸 `0.40 × 0.55 × 0.54 m`），与 `OmniCarryBox` 训练用的真实方箱（`0.310 × 0.310 × 0.340 m`, `0.6 kg`）不匹配。
- **解决**：已修复为默认强制绑定 `data/OmniCarryBox/box_spec.json`（若缺失直接报错而非静默回退）；日常启动仍建议显式传入 `--motion_folder data\OmniCarryBox`。

### Q4：为什么不能在名义站立启动时给当前 `Generator` 喂入零速站姿 `[q_bfs, 0×6, 0]`？
- **原因**：当前 `Generator` 为 `54D` 纯自回归模型（`use_last_action=True` 时盲视真实关节角与重力），且 `OmniCarryBox` 训练集在 `t=0` 全部处于中位数 `0.704 m/s` 的行进态，唯独终局填充帧是零速静止态。交叉消融实测显示：在启动时喂入零速站姿会直接命中终局不动点，使机器人原地死锁、`0°` 抓取率从 `4/4` 跌至 `0/4`。
- **解决**：无参考 clip 名义站立启动时，采用朝向箱心的行进引导初值刷新 `cmd_exec_hist`（或待执行 Phase II `--prepend_stand_start` 微调后再启用纯静态发车）。

### Q5：本地 Sim-to-Sim 报错提示加载了 890 维模型或维度不匹配怎么办？
- **原因**：误将 Stage 1 `refiner.pt`（依赖未来 8 帧特权真值，`890D`）传给了本地部署器。
- **解决**：本地 Sim-to-Sim 必须加载 Stage 2 输出的 `510D` **`tracker.pt`** 与 Stage 5 输出的 **`generator.ckpt`**。

### Q6：为什么 Stage 1 `Refiner` 之前在约 276 步抱起箱子时容易仰翻或高频抽风？
- **原因**：① 早期 `JointWorldModel` 缺少 `delta_rms` 按维度输出归一化且 `vel_loss_scale=0.1` 过小，导致速度高频颤振；② `108D` 特征漏掉躯干与前臂相对箱子坐标引发撞胸顶翻；③ DiPLO 原生猛提加速度过大与 SUGAR 软 PD 刚度错配。
- **解决**：确保使用 `v2` 及以上版本代码（`123D` 防碰撞特征 + `delta_rms` + 上下肢 `residual_mask` 解耦 + 确定性 32 步 BPTT + `1.65×` 起升拉伸数据集 `data/OmniCarryBox`）。

### Q7：Colab 训练/加载本地打包的数据或 `normalizer` 时遇到 NumPy 跨版本 pickle 报错怎么办？
- **原因**：本地 Windows（NumPy 2.x）与 Colab（NumPy 1.26）之间序列化对象模块路径存在差异（`numpy._core` vs `numpy.core`）。
- **解决**：工程已在 `sugar_rl/pickle_compat.py` 内置跨版本兼容反序列化器；在 Colab 构建环境时保持 `numpy==1.26.0`（或使用脚本内置加载接口）即可避免冲突。

### Q8：Colab 内嵌 TensorBoard 遇到第三方 Cookie 拦截白屏怎么办？
- **原因**：浏览器隐私策略限制 iframe 内嵌 TensorBoard 加载静态资源。
- **解决**：参照 `COLAB_LOG_AND_VIDEO_GUIDE.md`，使用 Colab 终端一键打包纯 `tfevents` 日志（自动排除 `.pt/.ckpt/.npz`）同步至 Google Drive 下载到本地，在 Windows PowerShell 运行 `tensorboard --logdir <日志目录>` 即可零卡顿查看曲线；或直接运行 Notebook Step 8.2 离线导出高清 PNG 训练曲线汇总图。

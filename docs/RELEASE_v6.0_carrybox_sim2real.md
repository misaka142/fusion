# Release `v6.0-carrybox-sim2real`（全 5 阶段正式冻结版本）

- **版本标签（Git Tag）**：`v6.0-carrybox-sim2real`
- **发布日期**：2026-12-11
- **分支**：`v3-carrybox-unified`
- **实验批次**：`CarryBox_sm_v6_sim2real_onboard`
- **训练平台**：2×RTX 4090（`airsea@222.210.35.205`）| **验证平台**：本地 Windows 500Hz MuJoCo Sim2Sim

---

## 一、 冻结权重三件套与 SHA256 校验指纹

本地只读归档目录：`outputs/releases/v6.0-carrybox-sim2real/ckpts/`  
服务器硬链接归档目录：`/home/airsea/YXM/fusion/outputs/releases/v6.0-carrybox-sim2real/ckpts/`

| 文件名 | 阶段 | 训练轮次 | 大小 (Bytes) | SHA256 |
| :--- | :---: | :---: | :---: | :--- |
| `refiner.pt` | Stage 1 Refiner (890-D) | 800 轮 | `168,977,627` | `e9ebc6d2b2cdfd08f61289d4393744a8652bb526ad6f5df107a02b24d0bd88a0` |
| `tracker.pt` | Stage 3 Tracker (510-D) | 1500 轮 | `162,543,819` | `f0c09dd7eb7dc8d6c138f5bed332184085a85c59fe7f74d06cf53e2ec80b28b2` |
| `generator_54d_v4.ckpt` | Stage 5 Diffusion Generator | 81 轮 (`val_loss=0.0021`) | `66,455,319` | `8eca8f1f08147ac9980c6eb4e22c563bc19655ab4c0bf525b83e247025edca8b` |

---

## 二、 核心验收指标（本地 500Hz MuJoCo 实测）

1. **单元测试**：`tests/test_mujoco_sim2sim.py` **8/8 PASS**，`tests/test_supermimic_fusion.py` **30/30 PASS**。
2. **Stage 1 Refiner（`eval_refiner.py`，原始未修正 `CarryBoxUnified_Steered`）**：
   - **`3/3 (100%)` 完美通关**，落点误差中位数 **`7.8 mm`**（服务器 IsaacLab 为 `7.3 mm`），末端直立率 `100%`。
3. **Stage 3 Tracker（`--mode replay`，7 条全类型 `rl_sample`）**：
   - **`7/7 (100%)` 完美通关**，平均落点误差 **`3.57 cm`**（最大 `4.71 cm`），箱体落地倾角 **`0.0°`**，末端直立率 `100%`。
4. **Stage 5 + Stage 3 完全闭环自主搬箱（`--mode autonomous`，零参考轨迹）**：
   - `S1` 直行 0.8 m：**通过**，落点误差 **`5.0 cm`**，`box_tilt=0.0°`，末端直立锁存 `0.755 m`；
   - `S2` 左斜向 `+0.35 m`：**通过**，落点误差 **`14.8 cm`**，`box_tilt=0.0°`，末端直立锁存 `0.756 m`；
   - `S3` 右斜向 `-0.35 m`：**通过**，落点误差 **`8.7 cm`**，`box_tilt=0.0°`，末端直立锁存 `0.755 m`；
   - `S4` 偏位起点 + 跨侧 1.2 m：**通过**，落点误差 **`13.4 cm`**，`box_tilt=0.0°`，末端直立锁存 `0.755 m`；
   - `S6` **Sim2Real 真机压力测试（Python API 注入 `action_delay_steps=1` + `cam_delay_steps=2` + `cam_zoh_period=2`，斜向目标；注：尚未接入盲区 FK 切换，且 CLI 暂未暴露相机延迟参数）**：**通过**，落点误差 **`6.2 cm`**，`box_tilt=0.0°`，末端直立锁存 `0.756 m`。

---

## 三、 一键运行与复现命令（Windows 本地 PowerShell）

### 1. 完全闭环自主搬箱（推荐：支持 `Ctrl + 鼠标右键` 拖拽绿色目标实时重规划）
```powershell
& 'D:\anaconda\envs\DRL_env\python.exe' d:\robot\rework\fusion\scripts\sim2sim\run_sim2sim.py `
  --task CarryBox `
  --mode autonomous `
  --tracker_ckpt d:\robot\rework\fusion\outputs\releases\v6.0-carrybox-sim2real\ckpts\tracker.pt `
  --generator_ckpt d:\robot\rework\fusion\outputs\releases\v6.0-carrybox-sim2real\ckpts\generator_54d_v4.ckpt `
  --obj_pos 0.55 0.0 0.14 `
  --target_pos 1.35 0.25 0.14 `
  --seed 42
```

### 2. 开启 20ms 动作延迟压力测试（注：`cam_delay_steps / cam_zoh_period` 暂仅在 `MuJoCoSim2SimRunner` Python API 中支持，将在机载改造 Phase 1 暴露至 CLI）
```powershell
& 'D:\anaconda\envs\DRL_env\python.exe' d:\robot\rework\fusion\scripts\sim2sim\run_sim2sim.py `
  --task CarryBox `
  --mode autonomous `
  --tracker_ckpt d:\robot\rework\fusion\outputs\releases\v6.0-carrybox-sim2real\ckpts\tracker.pt `
  --generator_ckpt d:\robot\rework\fusion\outputs\releases\v6.0-carrybox-sim2real\ckpts\generator_54d_v4.ckpt `
  --obj_pos 0.55 0.0 0.14 `
  --target_pos 1.35 0.25 0.14 `
  --action_delay_steps 1 `
  --seed 42
```

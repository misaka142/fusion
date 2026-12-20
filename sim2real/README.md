# `sim2real/` — Unitree G1edu-U2 Sim-to-Real 产物归档目录

> 默认使用 35° 支架 Gemini 335 与 PC2 已有 RGB-D 服务。先按手册执行 camera，悬空时不做地面标定。
>
> **硬件目标**：Unitree **G1 Edu 进阶版（`G1edu-U2`，29-DoF）**  
> **实机部署生效配置**：`sim2real/configs/g1edu_u2_v6_onboard.yaml`（**v6.0-carrybox-sim2real，箱体 `0.34 × 0.30 × 0.28 m`**，详见 [docs/G1_REAL_STEPS.md](../docs/G1_REAL_STEPS.md)）<br>
> **历史归档候选基线**：`sim2real_v1_rubber_hand`（早期 `0.31 × 0.31 × 0.34 m` 仿真归档，**实机请勿混用**）<br>
> **状态**：✅ 已完成 500 Hz MuJoCo Sim-to-Sim 基准与极限压测；🚧 **尚未进行真机实测验证**。  
> **完整硬件与迁移手册**：见 [docs/SIM2REAL_HARDWARE_GUIDE.md](../docs/SIM2REAL_HARDWARE_GUIDE.md)

---

## 目录结构

```text
sim2real/
├── README.md                          # 本说明文档（入 Git）
├── .gitignore                         # 屏蔽大权重 / ONNX / TensorRT / 原始日志，防误推 GitHub（入 Git）
├── configs/
│   └── g1edu_u2_rubber_hand.yaml      # 29-DoF SDK 关节序、PD 增益、默认站姿、推理与安全护栏配置（入 Git）
├── releases/
│   └── sim2real_v1_rubber_hand/       # 当前冻结候选版本（唯一正式归档）
│       ├── MANIFEST.json              # 元数据、commit、推理参数与全部仿真指标（入 Git）
│       ├── SHA256SUMS.txt             # 权重与配置 SHA256 校验清单（入 Git）
│       ├── box_spec.json              # 搬运箱体规格 0.31×0.31×0.34 m / 0.6 kg（入 Git）
│       ├── tracker_stand_v2.pt        # 510-D 底层 Tracker 权重（49.2 MB，本地/网盘保存，不入 Git）
│       └── generator_54d_v2.ckpt      # 54-D+EMA 高层 Generator 权重（66.5 MB，本地/网盘保存，不入 Git）
├── benchmarks/                        # 该候选版本对应的 MuJoCo 500 Hz 评测 JSON 报告（入 Git）
│   ├── bench_stand_v2_gen_v2_clips.json
│   ├── bench_stand_v2_gen_v2_oblique.json
│   └── bench_stand_v2_gen_v2_delay1.json
├── exports/                           # 预留：未来导出的 ONNX / TensorRT FP16 推理模型（二进制不入 Git）
└── logs/                              # 预留：未来真机实测 LowState/LowCmd/IMU 落盘日志（不入 Git）
```

---

## 关键部署约束（摘要）

- **控制频率**：`Tracker` **50 Hz**（硬实时，目标推理 `< 2 ms`）+ `Generator` **2.5 Hz**（异步双缓冲，`interval = 20` 步）。
- **硬延迟红线**：端到端控制延迟（`LowState` → 推理 → `LowCmd`）推荐 **`≤ 15 ms`**（`20 ms` 在自由起步+噪声下已跌至边缘，`30~40 ms` 断崖失稳；默认关闭 `substep_interp` 避免额外 `+10 ms` 群延迟）。
- **自由起步模式**：必须使用 **`init_cmd_mode = "walk_guide"`**（在 `t = 0` 给 `last_command` 朝向箱子的虚拟初速度先验，消除 `zero_stand` 的退后撤离多模态歧义）。
- **坐标系对齐**：`base_ang_vel` / `project_gravity` 读 **`pelvis` 主 IMU**；`obj_pos_b` / `obj_ori_b` 位于 **`torso_link`**（须经 3 轴腰部 FK 或直接标定至 `torso_link`）。
- **关节序置换**：IsaacLab BFS 序与 `unitree_sdk2` `0..28` 序不一致，部署时必须做 `sdk_to_policy` / `policy_to_sdk` 映射。

---

## 快速校验与本地 MuJoCo 复现（Windows 本地 PowerShell）

```powershell
# 1) 校验冻结权重 SHA256 完整性
Set-Location D:\robot\rework\fusion\sim2real\releases\sim2real_v1_rubber_hand
Get-Content SHA256SUMS.txt | ForEach-Object {
    $expected, $file = $_ -split '\s+', 2
    $actual = (Get-FileHash $file -Algorithm SHA256).Hash.ToLower()
    if ($actual -eq $expected) { "[OK]   $file" } else { throw "[FAIL] $file hash mismatch!" }
}

# 2) 使用冻结权重运行自由起步（walk_guide）MuJoCo 回放（已实测通过）
#    注：--substep_interp 会额外引入约 +10 ms（0.5 步）线性插值群延迟，
#        请勿与 --action_delay_steps 1 (20 ms) 叠加（否则总延迟 ~30 ms 超出 0~20 ms 训练包络）
Set-Location D:\robot\rework\fusion
D:\anaconda\envs\DRL_env\python.exe scripts/sim2sim/run_sim2sim.py `
  --task CarryBox --mode autonomous `
  --tracker_ckpt "sim2real\releases\sim2real_v1_rubber_hand\tracker_stand_v2.pt" `
  --generator_ckpt "sim2real\releases\sim2real_v1_rubber_hand\generator_54d_v2.ckpt" `
  --obj_pos 1.15 0.0 0.17 --target_pos 1.85 0.0 0.17 `
  --init_cmd_mode walk_guide `
  --seed 1 --device cuda

# 3) 可选：仅开 --substep_interp 模拟 ~10 ms 轻度延迟 + 平滑插值（已实测通过）
D:\anaconda\envs\DRL_env\python.exe scripts/sim2sim/run_sim2sim.py `
  --task CarryBox --mode autonomous `
  --tracker_ckpt "sim2real\releases\sim2real_v1_rubber_hand\tracker_stand_v2.pt" `
  --generator_ckpt "sim2real\releases\sim2real_v1_rubber_hand\generator_54d_v2.ckpt" `
  --obj_pos 1.15 0.0 0.17 --target_pos 1.85 0.0 0.17 `
  --init_cmd_mode walk_guide --substep_interp `
  --seed 1 --device cuda
```

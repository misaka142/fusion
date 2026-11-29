# SuperMimic × SUGAR 自主闭环搬箱（CarryBox）五大问题深度诊断与渐进修复技术方案书（v2.0 评审修订版）

> **文档版本**：`v2.0`（融合专家评审意见与多随机种子交叉消融实测后的修订定稿）  
> **当前状态**：已完成评审意见逐条核验与方案修正，待确认后按 **Phase 0 → Phase I → Phase II → Phase III** 顺序实施代码改动  
> **适用基线实验**：`CarryBox_sm_v3_palmgrasp_lafan_full`（Unitree G1 29-DoF 全身移动操作）  
> **任务范围界定**：聚焦闭环测试暴露的 **5 项核心控制与规划问题（P1~P5）**；**“摔倒后自主爬起（倒地站立）”按项目需求明确排除在本次范围之外**。  
> **研发与训练工作流**：Windows 本地编码、基准入库与 MuJoCo Sim-to-Sim 验证 → GitHub 同步 → Google Colab GPU 增量微调（Google Drive 持久化）→ 下载回本地验收

### 版本修订摘要（v1.0 → v2.0 关键修正项）
1. **补入 P1 首要根因（`M1.0`）**：定位并证实推理端 `last_command` 喂入的是 `t-1` 帧而非训练端的 `t-5` 帧（超前 4 帧），将其列为最高优先级零训练修复项。
2. **修正架构与权重元数据事实**：更正 `Generator` 实际结构为 **`54D` 纯自回归输入**（`use_last_action=True` 时不输入 `joint_pos` 与 `project_gravity`）+ 12 层 `TransformerForActionDiffusion` 主干（`train_generator_workspace.yaml` `n_layer=12`）；更正 `tracker.pt` 实际轮数为 `iteration = 3800`。
3. **修复箱体几何静默回退隐患（`M1.1`）**：修复未传 `--motion_folder` 时回退至错误尺寸 `small_box`（`0.40×0.55×0.54 m`）的问题，`CarryBox` 强制绑定 `data/OmniCarryBox/box_spec.json`（`0.310×0.310×0.340 m, 0.6 kg`），并同步更新 `Spec` 质量与静止半高 `z = 0.170 m`；同时修复同时传入 `--motion_folder` 与 `--obj_pos` 时误沿用参考轨迹第 0 帧行进姿态的问题。
4. **交叉消融修正 `reset()` 初值陷阱**：实测证实若将名义站立 `reset()` 的 `last_command` 设为零速站姿 `[q_bfs, 0×6, 0]`，会因命中 `54D` 纯自回归模型的终局不动点导致抓取率从 `4/4` 暴跌至 `0/4`（因训练集 `t=0` 全为中位数 `0.704 m/s` 的行进态），据此给出分场景初值对齐策略。
5. **重构离线 HER 与归一化器保护（`M2`）**：删除无物理因果关系的“前序滑窗回填”与自相矛盾的“原目标 `0.12 m` 误差过滤”，仅对通过物理稳态门禁的终局窗口执行 HER 重标定；新增热启动 `normalizer.pkl` 极值并集保护。
6. **修正斜角绕行几何与测试距离分布（`M3`）**：将几何不可行的“单段单调圆弧”修正为 **S 形双段反向转弯/侧移转正拼接**，统一测试与增广距离至 $[0.95, 1.50]\text{ m}$，并新增 **Phase 0 Tracker 级 Sim-to-Sim 对照基线**。

---

## 一、项目背景与当前系统基线（System Context & Baseline）

### 1.1 机器人本体与操作对象物理规格

1. **机器人本体（Unitree G1 29-DoF）**：
   - 双腿 $12$ DoF + 腰部 $3$ DoF + 双臂 $14$ DoF，共 **29 个受控关节**；底层采用 **500 Hz 隐式位置 PD 执行器**（与 IsaacLab `ImplicitActuatorCfg` 同构）。
   - 末端执行器：**无灵巧手指**，左右腕末端刚性连接平坦橡胶掌（`left/right_rubber_hand`，MuJoCo 橡胶垫摩擦系数设为 `1.2`），依靠双掌在箱体两侧平面上的法向夹紧力与静摩擦托抱抓取。
2. **操作对象（`CarryBox` 标准正方箱）**：
   - 定义于 [`data/OmniCarryBox/box_spec.json`](file:///D:/robot/rework/fusion/data/OmniCarryBox/box_spec.json)：正四棱柱刚体，尺寸 $0.310 \times 0.310 \times 0.340\text{ m}$（静止半高 $0.170\text{ m}$），绕竖直 Z 轴具 $C_4$（$90^\circ$）对称性，标定质量 $0.6\text{ kg}$。
   - **重要工程警示**：仓库旧默认资产 `descriptions/objects/small_box` 尺寸为 `0.40 × 0.55 × 0.54 m`（非正方形且半高不符），当前 [`scene_builder.py`](file:///D:/robot/rework/fusion/scripts/sim2sim/scene_builder.py#L386-L445) 在未显式传入 `--motion_folder` 时会静默回退到该错误箱体，必须在 Phase 0 彻底封堵。

### 1.2 SuperMimic × SUGAR 三阶段级联控制架构（已核实精确维度）

```mermaid
flowchart LR
    subgraph HighLevel["高层规划器 Generator (10 Hz 预测 / 2.5 Hz 刷新)"]
        Obs54["54D 纯自回归观测 (use_last_action=True)<br/>obj_b(9) + target_obj_b(9) + last_action(36)<br/>[注：盲视真实关节角与重力！]"] --> Trans["TransformerForActionDiffusion<br/>(12层8头, 16-step DDIM)"]
        Trans --> Act8["8步×36D 动作序列 (10 Hz)"]
        Act8 --> Interp["线性插值 F.interpolate<br/>36帧×36D 指令块 (50 Hz)"]
    end

    subgraph MidLevel["中层全身追踪器 Tracker (50 Hz)"]
        Interp -- "每20步(0.4s)重采样<br/>取当前帧 cmd_36" --> Obs510["510D 追踪观测<br/>cmd_36(36) + 5帧本体历史(465)<br/>+ obj_b(9) [不含target]"]
        Obs510 --> Policy["SuperMimic Actor MLP<br/>+ 全身参考关节残差 q_ref"]
    end

    subgraph LowLevel["底层物理与执行器 (500 Hz)"]
        Policy -- "29D 目标关节角 q_target" --> PD["500 Hz 隐式 PD 控制器<br/>(decimation = 10)"]
        PD --> Sim["MuJoCo / Isaac Sim 刚体接触动力学"]
    end

    Sim -- "本体历史 + 箱体相对位姿 (50 Hz)" --> MidLevel
    Sim -- "仅反馈 obj_b 与 target_obj_b (10 Hz)" --> HighLevel
    Interp -. "历史已执行指令反馈 (训练t-5 vs 现推理t-1!)" .-> Obs54
```

- **Stage 1 全知精炼教师 `Refiner`（50 Hz）**：输入 890D 特权观测，通过 SuperMimic 32 步可微关节世界模型 BPTT 将运动学拼接参考轨迹转化为物理可行轨迹（[`scripts/supermimic/train.py`](file:///D:/robot/rework/fusion/scripts/supermimic/train.py)）。
- **Stage 2 盲视全身追踪器 `Tracker`（50 Hz）**：输入 **510D** 观测 = 当前单帧指令 `cmd_36`（`[ref_joint_pos(29), ref_root_lin_vel_b(3), ref_root_ang_vel_b(3), contact(1)]`）+ 5 帧本体感知历史 `465D` + 当前箱体相对躯干位姿 `9D`（不含目标点）。启用全身关节参考残差偏置（`use_ref_residual=True, legs_use_residual=True`，[`networks.py` 第 271~275 行](file:///D:/robot/rework/fusion/source/sugar_rl/sugar_rl/supermimic/networks.py#L271-L275)）；训练期对箱体质量做 `scale ∈ [0.5, 2.0]`（即 `0.3 ~ 1.2 kg`）随机化。
- **Stage 3 高层条件扩散规划器 `Generator`（10 Hz 规划 / 50 Hz 插值）**：主干为 12 层 `TransformerForActionDiffusion`（[`train_generator_workspace.yaml` 第 54 行](file:///D:/robot/rework/fusion/source/sugar_il/sugar_il/config/train_generator_workspace.yaml#L54)）。由于配置启用了 `use_last_action=True`，根据 [`sugar_il_wrapper.py` 第 258~263 行](file:///D:/robot/rework/fusion/source/sugar_il/sugar_il/wrapper/sugar_il_wrapper.py#L258-L263)，**模型完全不接收机器人真实 `joint_pos` 与 `project_gravity`，实际输入仅为 `54D` = `obj_pos_b(3) + obj_ori_6d(6) + target_obj_pos_b(3) + target_obj_ori_6d(6) + last_action(36)`**（`robot_state_net.0.weight` 形状实测为 `[256, 36]`）。这意味着 `Generator` 在机器人状态维度上是**纯开环自回归**的。

### 1.3 当前已训练权重与数据集基线

1. **参考运动数据集 [`data/OmniCarryBox`](file:///D:/robot/rework/fusion/data/OmniCarryBox)（177 条轨迹）**：前半段全部为 `LAFAN1` 直线行进段（实测 `t=0` 第 0 帧根节点水平线速度中位数高达 **`0.704 m/s`**，最小值 `0.478 m/s`，**不存在静态站立发车帧**），经双足焊死下蹲过渡衔接到 DiPLO SBTO 起升搬运段。
2. **基线模型权重（`CarryBox_sm_v3_palmgrasp_lafan_full`）**：
   - `refiner.pt`：5000 轮训练完成，Stage 6.2 Rollout 经 `--max_final_obj_err 0.08` 筛选产出 `refiner/rl_dataset`；
   - [`tracker.pt`](file:///D:/robot/rework/fusion/outputs/CarryBox_sm_v3_palmgrasp_lafan_full/ckpts/tracker.pt)：实测元数据为 **`iteration = 3800`**（已越过 `bc_anneal_iters = 3500`）。在本地 MuJoCo 对原始运动学 `OmniCarryBox` 177 条做 Replay 存活率为 `57/177 (32.2%)`，中位终点误差 `0.371 m`（注：需在 Phase 0 补测其在真实训练分布 `refiner/rl_dataset` 上的 Isaac vs MuJoCo Replay 对照指标，以剥离运动学不可行轨迹与底层 Sim-to-Sim 差距）；
   - Stage 6.4 轨迹采集：按 `rollout_window_length = 200, rollout_start_distance = 100` 每次从参考状态独立 reset 滑窗采集出 `8222` 条 `trajectory_complete` `.npz`，转换为 10 Hz `il_dataset`；
   - [`generator.ckpt`](file:///D:/robot/rework/fusion/outputs/CarryBox_sm_v3_palmgrasp_lafan_full/ckpts/generator.ckpt)：训练 150 Epochs，`val_action_mse_error` 在 Epoch 130 达 `0.0078`（Epoch 150 为 `0.0089`）。

---

## 二、五大待解决问题与现象基准（Problem Statement）

| 编号 | 问题描述 | 已复现现象与定量实测证据（MuJoCo 500Hz，真实 `0.31 m` 箱体） |
| :---: | :--- | :--- |
| **P1** | **行走过程存在周期性轻度抖动/顿挫** | 每隔 20 步（`0.4 s`）块切换边界处，29D 关节指令跳变 `\|\|Δq_cmd\|\|` 均值达 **`0.31 ~ 0.76 rad`**，而块内单步均值仅 **`0.070 rad`**（边界跳变约为块内步长的 **`4.5 ~ 10.8×`**）。 |
| **P2** | **搬箱放置到目标位置的精度有偏差** | 闭环放置落点常提前或偏侧，实测代表性 clip 最终水平误差集中在 **`0.10 ~ 0.30 m`**（多 clip × 多 seed 中位数约 `0.28 m`）。 |
| **P3** | **放完箱子后站在原地抖动（含抓空/起点死锁）** | 1) 实测当落点误差 `<= 0.15 m` 时放后安静（`post_qvel = 0.61 ~ 0.83 rad/s`），当误差 `>= 0.20 m` 时 `Generator` 持续输出非零速度指令导致原地抽动（`post_qvel = 3.84 ~ 6.02 rad/s`，冻结静态指令后降至 `0.431 rad/s`）；<br/>2) 连续抓空（`traj3`）或向纯自回归输入喂入零速站立初值时，机器人陷入原地一动不动的死锁。 |
| **P4** | **箱子以斜角（棱角朝前）对着机器人时抓不到** | 在 `dist=0.65m, target=(1.35,0,0.17)` 4-seed 扫描下，`0°` 与 `90°` 为 `4/4` 抓起，而 `30° / 45° / 135°` 全部 `0/4` 抓空；且若拉大距离至 `0.95 m` 或偏移 `target_y=0.20 m`，因名义静态起点偏离训练 `t=0` 行进分布，连 `0°` 成功率也下降至 `1/4`。 |
| **P5** | **搬箱行走及放箱后移动不够稳健** | 持箱高重心状态下受 2.5 Hz 指令跳变冲击明显；同时放箱松手后的参考尾段中位数仅 `48` 帧（`0.96 s`）、位移仅 `0.163 m` 且末帧未减速归零，收尾与二次移动抗扰余量偏低。 |

---

## 三、第一性原理根因重构（Root-Cause Analysis）

### 3.1 P1（兼及 P2、P5）首要根因：推理端 `last_command` 时序超前 4 帧 + 多模态重采样无过渡

1. **训练与推理存在 4 帧（`80 ms`）时序错位（核心发现）**：
   - **训练端**：[`process_tracker_rollout.py` 第 138~139 行](file:///D:/robot/rework/fusion/scripts/sugar_rl/process_tracker_rollout.py#L138-L139) 先按 `stride = 5`（50 Hz → 10 Hz）降采样，再构造 `last_action[k] = action[k - 1]`。因此在 50 Hz 物理时间轴上，时刻 $t$ 对应的条件输入 `last_action` 是 **$t - 5$ 帧** 的指令。
   - **推理端**：[`policy_runner.py` 第 620 & 723 行](file:///D:/robot/rework/fusion/scripts/sim2sim/policy_runner.py#L620) 与 [`commands.py` 第 1491~1500 行](file:///D:/robot/rework/fusion/source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L1491-L1500) 喂入 `Generator` 的却是刚刚执行完的 **$t - 1$ 帧** 指令！
   - **数学后果**：由于 `Generator` 是 `54D` 纯自回归模型（看不见真实关节角），它把 $t - 1$ 帧误认为 $t - 5$ 帧并向前推演一步（5 帧），导致新生成块的第 0 帧相位直接往未来跳越了约 **4 帧**，在每 20 步边界处必然产生约 $5\times$ 块内步长的相位阶跃！
   - **实测验证**：在 4 clips × 2 seeds 对照实验中，仅将 `last_command` 修正为读取 `t - 5` 帧（零训练），块边界跳变均值即从 `0.31 ~ 0.61 rad` 骤降至 **`0.15 ~ 0.20 rad`**（边界/块内比从 `4.0~8.6×` 降至 `1.9~2.5×`），同时放箱中位误差也从 `~0.28 m` 缩小至 `~0.12 m`！
2. **次要叠加因素**：修正 `t - 5` 后仍余留 `~2.0×` 的多模态随机采样方差（每次从独立高斯噪声 DDIM 采样），通过 `use_ref_residual=True, legs_use_residual=True` 直通全身 PD 执行器，可进一步由短窗 Cross-Fade 与 Tracker 平滑正则消除。

### 3.2 P2 与 P3 核心根因：`54D` 纯自回归盲视特性 + Stage 6.4 监督偏差 + 收尾非零速度泄漏

1. **未做终局 Hindsight Goal Relabeling 导致系统性放箱偏置（解释 P2）**：
   - [`commands.py` 第 743~751 行](file:///D:/robot/rework/fusion/source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L743-L751) 记录的是期望目标 `self.obj_target_pos_w` 而非实际落箱位置，且 Stage 6.4 未过滤 `bad_obj_pos < 0.30 m` 内的偏差样本，使 `Generator` 学到了“距目标尚差 `15~25 cm` 时即可松手结束”的偏置。
2. **`end_padding` 非零速度泄漏 + 分布夹缝振荡（解释 P3 放后原地抖动）**：
   - [`process_tracker_rollout.py` 第 156~161 行](file:///D:/robot/rework/fusion/scripts/sugar_rl/process_tracker_rollout.py#L156-L161) 在终局追加 7 帧 `end_padding` 时直接 `np.repeat(last_frame, 7)`，未将 `action[:, 29:36]`（参考线速度、角速度、接触标志）清零（原始参考数据末帧线速度中位数达 `0.374 m/s`、角速度达 `0.787 rad/s`，需在 `il_dataset` 上同步核验 `ref_*` 残留幅度）。
   - 当实际落点落在 `0.20 ~ 0.30 m` 夹缝区时，`Generator` 同时受到未清零的收尾速度标签与未归零的 `target_obj_pos_b` 驱动，向 `Tracker` 持续发送“关节不动但基座高速移动/旋转”的自相矛盾指令，引发剧烈原地抽动。
3. **`54D` 纯自回归的不动点锁死与 `t=0` 行进态分布失配（解释 P3 死锁与名义站立敏感性）**：
   - 因为 `Generator` 看不见真实本体状态，完全依赖 `last_action(36D)` 感知自身运动阶段；且训练集中所有轨迹在 `t=0` 全处于中位数 **`0.704 m/s` 的行进态**，唯独在任务终局 `end_padding` 才出现零速站立帧。
   - 因此，无论是在连续抓空后采样偶然落入静态帧（如 `traj3`），还是在名义站立 `reset()` 时人为喂入零速站姿 `[q_bfs, 0×6, 0]`（实测 4 seeds 下 `0°` 抓取率从 `4/4` 跌至 **`0/4`**），都会直接命中终局不动点，导致 `Generator` 锁死在原地不再迈步！

### 3.3 P4 真实根因：角度分布截断 + 对角跨度膨胀 + S 形绕行几何约束

1. **数据集角度截断与对角跨度几何冲突**：
   - `OmniCarryBox` 177 条轨迹由 [`convert_diplo_to_sugar.py` 第 1357 行](file:///D:/robot/rework/fusion/scripts/sugar_rl/convert_diplo_to_sugar.py#L1357) 硬编码沿箱面法线 `±3.5°` 直线趋近生成，抓取瞬间相对偏航角 `mod 90°` 从未超过 `32.5°`（中位数 `11.5°`）。`54D` `Generator` 从未学过根据 `obj_ori_6d` 调整接近轨迹。
   - 当 $45^\circ$ 正方箱尖棱朝前时（虽然 MuJoCo 默认取两几何体摩擦系数 `max(1.2, 0.75) = 1.2 > 1`，而 Isaac 训练期取 `multiply` 均值约 `0.52 < 1`），箱体横向跨度膨胀为 $0.310\sqrt{2} = 0.438\text{ m}$、左右竖棱后移 $0.219\text{ m}$；机器人按 `0.310 m` 平面习得的前伸深度与合掌宽度只会拍在前棱两侧斜面上，导致滑脱或推偏箱子。
2. **平面运动学几何约束：单段单调弧线不可行，必须走 S 形路径**：
   - 设箱心在原点、目标抓取面法线沿 $-X$ 轴（停步点位于 $(-0.53, 0)$，终态朝向 $\psi_{\text{end}} = 0^\circ$）。若机器人从偏离面法线 $45^\circ$ 的第三象限 $(-d\cos 45^\circ, -d\sin 45^\circ)$ 出发且初始正对箱心（$\psi_0 = +45^\circ$），则目标停步点位于初始视线射线的**左侧**，而终态朝向却需要相对初始朝向**右转 $45^\circ$**！
   - 单调左转或单调右转的单段圆弧在几何上无法同时满足横向左移与航向右转，**必须采用 S 形曲线（先向左前方斜跨平移切入面法线延长线，再向右转正对准箱面）**，且初始距离 $d$ 需留足步态机动空间（如 $d \in [0.95, 1.50]\text{ m}$，而非贴脸的 `0.65 m`）。

### 3.4 Tracker 级底层 Sim-to-Sim 差距混淆（M0 必查项）

当前 `tracker.pt` 在原始运动学 `OmniCarryBox` 上的 MuJoCo Replay 存活率为 `32.2%`。由于 `OmniCarryBox` 是未经动力学精炼的拼接轨迹，而 `Tracker` 实际是在 `Refiner` 产出的物理可行集 `refiner/rl_dataset` 上训练的，必须在 Phase 0 在同一份 `rl_dataset` 上做 **Isaac Sim vs MuJoCo Replay 对照**，定量确认底层执行器/接触摩擦是否存在显著 Sim-to-Sim 偏差，避免混淆高层与底层问题。

---

## 四、四阶段渐进修复与增量微调工程方案（Detailed Engineering Plan）

### 4.0 沙盒实测已证伪的 4 条避坑红线（实现时严禁触碰）

> [!WARNING]
> 1. **严禁对当前 `Generator` 在名义站立 `reset()` 或脱困时喂入零速站姿 `[q_bfs, 0×6, 0]`**：交叉消融（`task-558`，4 seeds）已证实该输入会直接命中纯自回归模型的终局不动点，使 `0°` 抓取率从 `4/4` 暴跌至 **`0/4`**！
> 2. **严禁在回合运行中途动态切换方箱的 $C_4$（$90^\circ$）对称角**：转身跨过 $45^\circ$ 分界线会导致 `obj_ori_b` 瞬时跳变 $90^\circ$，实测引发 `clip 109 / 136` 摔倒。
> 3. **严禁在松手后未验证躯干直立与低角速度前过早冻结指令**：在后退单脚过渡帧冻结姿态会导致慢速倾倒（`clip 19`）。
> 4. **严禁在推理端伪造偏移 `obj_pos_b` 欺骗 `Generator`**：破坏观测几何自洽性会导致原本成功的样本停在箱前不弯腰。

---

### 4.1 总体路线图：从零训练对齐到按需增量微调

```mermaid
flowchart LR
    P0["Phase 0：零训练基础对齐与诊断 (本地)<br/>• M0: rl_dataset 双端 Replay 对照 + 多seed评测脚本入库<br/>• M1.0: last_command 修正为 t-5 + 分场景初值对齐<br/>• M1.1: CarryBox 强制绑定 box_spec.json 禁回退 small_box"] --> P1["Phase I：零训练推理微整形 (本地)<br/>• M1.2: K=4 短窗 Cross-Fade (在M1.0后重测验证)<br/>• M1.3: 四重稳态到位锁存 + 换seed行进态脱困"]
    P1 --> P2["Phase II：离线重构 + 仅微调 Generator (Colab ~1h)<br/>• M2.1: 仅终局物理门禁 + HER重标定 + zero_pad_vel + 静态发车帧<br/>• M2.2: normalizer极值并集保护 + 热启动微调 Generator 60轮"]
    P2 --> P3["Phase III：S形绕行增广 + 级联微调 (Colab ~4h)<br/>• M3.1: 两段反向转弯S形拼接 + 全量统一减速收尾 + 统一测试距离<br/>• M3.2: 热启动微调 Tracker 800轮 -> 串联M2微调 Generator"]
```

---

### 4.2 Phase 0（本地，零训练）：基础时序/几何对齐与底层 Sim-to-Sim 对照

#### M0：入库可复现评测套件与 `Tracker` 双端 Sim-to-Sim 对照
- **新增文件**：`scripts/sim2sim/eval_benchmarks.py`（提交入库，固化全部随机种子列表 `seeds=[0,1,2,3,4]`、初始位姿与分阶段指标统计逻辑，杜绝临时脚本口径不一）。
- **双端 Replay 对照**：在 `refiner/rl_dataset` 子集上分别运行 Isaac Sim 与 MuJoCo 500Hz `--mode replay`，对比存活率、关节跟踪误差与终点箱体误差。若双端差距 `> 15%`，优先在 Phase 0 核准 MuJoCo 接触阻尼 `solimp/solref` 与手掌/地面摩擦组合参数。

#### M1.0（最高优先级）：双端修复 `last_command` 5 帧时序滞后与 `reset()` 初值分布对齐（治 P1、改善 P2/P3）
- **改动文件**：[`scripts/sim2sim/policy_runner.py`](file:///D:/robot/rework/fusion/scripts/sim2sim/policy_runner.py) 与 [`source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py`](file:///D:/robot/rework/fusion/source/sugar_rl/sugar_rl/tasks/locomanip/mdp/commands.py#L1491-L1500)。
- **1) `t - 5` 时序对齐**：维护长度为 `5` 的 FIFO 已执行指令队列 `cmd_exec_hist`（保存 BFS 关节序下的 36D 指令）。每执行完 1 个 50 Hz 控制步推入刚执行的指令；在构造 `Generator` 观测时严格读取 **`cmd_exec_hist[0]`（即 $t - 5$ 帧）**，与 `process_tracker_rollout.py` 的 `::5` 右移一位定义 100% 同构。
- **2) 分场景 `reset()` 初值对齐（规避零速不动点锁死）**：
  - **当加载了参考轨迹（`self.clip is not None`）时**：用参考 clip 第 0 帧的真实指令 `[q_bfs[0], v_lin_b[0], w_ang_b[0], contact[0]]` 填满长度为 5 的 `cmd_exec_hist`（严格匹配训练 `start_padding` 的 `action[0]`）；
  - **当无参考轨迹独立名义站立启动（`self.clip is None`）时**：针对未重训的基线 `Generator`（训练集 `t=0` 最小行进速度 `0.478 m/s`），计算水平指向箱体中心的单位方向在躯干系下的投影，用行进引导初值 `[当前 q_bfs, v_x_guide (0.50 m/s), v_y_guide, 0, 0, 0, w_yaw_guide, 0]` 初始化 `cmd_exec_hist`（待 Phase II 补入静态起步训练帧后再切换为纯静态初值）。

#### M1.1：统一 `CarryBox` 箱体几何与质量来源，废除 `small_box` 静默回退
- **改动文件**：[`scripts/sim2sim/scene_builder.py`](file:///D:/robot/rework/fusion/scripts/sim2sim/scene_builder.py#L386-L445)。
- **具体逻辑**：当 `task_name == "CarryBox"` 且用户未传 `--motion_folder` 时，自动查找默认路径 `_FUSION_ROOT / "data" / "OmniCarryBox" / "box_spec.json"` 加载 `0.310 × 0.310 × 0.340 m` 网格与 `"mass_kg": 0.6`；若未找到合法 `box_spec.json` 直接抛出 `FileNotFoundError`，严禁静默回退至 `0.40 × 0.55 × 0.54 m` 的 `descriptions/objects/small_box`。

---

### 4.3 Phase I（本地，零训练）：跨块平滑过渡与到位稳态锁存

#### M1.2：在 `M1.0` 基础上叠加 $K = 4$ 帧短窗 Cross-Fade（进一步打磨 P1、P5）
- 在完成 `M1.0`（块边界跳变已降至 `0.15~0.20 rad`）之后，在 `_run_generator_inference()` 对前 35 维连续指令叠加旧块 `[20:24]` 与新块 `[0:4]` 的 4 帧线性融合 $\alpha_k \in \{0.2, 0.4, 0.6, 0.8\}$，并在多 seed 基准集上实测对比开启前后的边界跳变与脚底滑移（确认无异相步态抵消副作用后保留，预期将跳变进一步压向 `<= 0.12 rad`）。

#### M1.3：四重稳态放箱到位锁存与 KISS 死锁脱困（治 P3，不掩盖 P2 评估）
- **放箱到位锁存**：保留四重物理稳态判据（`has_lifted_box == True`、`obj_z < rest_z + 0.03 m`、`||v_obj|| < 0.04 m/s` 且 `goal_dist_xy < 0.32 m`、`contact_cmd < 0.20`、`proj_grav_z < -0.965` 且 `||w_base|| < 0.20 rad/s` 连续 `35` 步 = `0.70 s`）触发平滑锁存；目标框被拖离 `> 0.38 m` 时自动解锁。
- **评估隔离原则**：**所有 P2 放箱落点误差 KPI 必须在箱体首次落稳瞬间（锁存触发之前）记录**，防止锁存门限掩盖真实放置偏差。
- **KISS 死锁脱困**：若未举箱阶段连续 3 个块（`60` 步）指令速度与真实关节角速度均趋近于零，直接更换随机种子并用 `M1.0` 的行进引导初值刷新 `cmd_exec_hist` 重新采样。
- *(注：原 $C_4$ 静态朝向归约降级为默认关闭的可选 CLI 开关 `--canonicalize_box_c4`，保持主链路精简。)*

---

### 4.4 Phase II（Colab ~1 小时，不重训 RL）：离线数据重构 + 仅热启动微调 `Generator`（根治 P2、P3）

#### M2.1：升级 [`scripts/sugar_rl/process_tracker_rollout.py`](file:///D:/robot/rework/fusion/scripts/sugar_rl/process_tracker_rollout.py)
明确新增以下 CLI 参数并完善离线重构逻辑：
1. `--out_zarr_name`（默认 `"il_dataset"`）：指定输出 Zarr 目录名，不覆盖原始数据集；
2. **先打印诊断统计**：遍历 `raw_npz/trajectory_complete/*.npz`，统计并打印 `Tracker` 真实采集到的 `ref_root_lin_vel_b[-1]` 与 `ref_root_ang_vel_b[-1]` 分布以及终局原目标误差分布；
3. `--hindsight_relabel`（**仅作用于终局窗口 + 纯物理稳态门禁**）：
   - **严禁回填前序滑窗**（因各滑窗为独立 reset rollout，无跨窗因果联系）；
   - **删除原目标 `0.12 m` 误差过滤**（避免将 HER 正好能修正的系统偏差样本误删），**仅实施纯物理完成度门禁**：对 `rollout_end >= original_max_timestep - 1` 的终局窗口，要求末帧箱体直立（$R(\mathbf{q}_{\text{obj}}^w[-1])_{2,2} \ge 0.94$）、已落地（`obj_pos_w[-1, 2] <= 0.195 m`）、静止（`||obj_lin_vel_w[-1]|| <= 0.08 m/s`）、双手已松开（`hands_contact_label[-1] == False`）且机器人未倾倒（`project_gravity[-1, 2] < -0.90`）。不满足物理稳态的异常终局窗口予以剔除；
   - 对通过物理门禁的终局窗口，令 $\mathbf{p}_{\text{goal,HER}}^w = \mathbf{p}_{\text{obj}}^w[-1],\; \mathbf{q}_{\text{goal,HER}}^w = \mathbf{q}_{\text{obj}}^w[-1]$，调用 `subtract_frame_transforms_np` 重算该窗口全序列的 `target_obj_pos_b` 与 `target_obj_ori_b`。
4. `--zero_pad_vel`：对终局追加的 7 帧 `end_padding`，强制将 `action[:, 29:36]`（参考线速度、角速度、接触标志）置为 `0.0`，并同步移位更新填充段的 `last_action`。
5. `--prepend_stand_start`：针对 `rollout_start == 0` 的起始窗口，将原本复制 1 帧行进态 `start_padding` 升级为前置 3 帧（10 Hz，`0.3 s`）从“零速站姿 `[q_stand, 0×6, 0]`”平滑过渡到 `action[0]` 的启动引导帧，从训练分布源头让 `Generator` 学会从静态站立（`v=0`）直接发车！

#### M2.2：归一化器尺度兼容保护（Normalizer Union Protection）与 `Generator` 热启动微调
- **解决 `limits` 归一化尺度漂移**：[`train_generator_workspace.py` 第 116~133 行](file:///D:/robot/rework/fusion/source/sugar_il/sugar_il/workspace/train_generator_workspace.py#L116-L133) 在新目录不存在 `normalizer.pkl` 时会重新拟合 `min/max -> [-1, 1]` 并覆盖热启动模型的旧 `normalizer`。我们将新增辅助脚本/逻辑：读取 `ckpts/generator.ckpt` 中的旧 `normalizer` `input_stats` 与新数据集 `il_dataset_her` 的 `min/max`，打印各字段范围偏移量，并取**新旧 `[min, max]` 并集**调用 `SingleFieldLinearNormalizer` 预生成 `normalizer.pkl` 写入微调输出目录，确保预训练权重输入/输出尺度连续且不触发 `clip_sample=True` 截断。
- **低学习率微调**：以 `policy.start_ckpt_path=ckpts/generator.ckpt`、`optimizer.lr=1e-4`、`num_epochs=61` 微调约 45~55 分钟，评估 P2 与 P3 是否已达标。

---

### 4.5 Phase III（Colab ~4 小时，按需推进）：S 形绕行增广 + 全量统一收尾 + 级联热启动微调（根治 P4）

#### M3.1：S 形双段绕行拼接与全量统一减速收尾（构建 `OmniCarryBox_v4_oblique`）
1. **S 形路径拼接解决 $30^\circ \sim 45^\circ$ 几何约束（扩展 [`lafan_walk_stitcher.py`](file:///D:/robot/rework/fusion/scripts/sugar_rl/lafan_walk_stitcher.py)）**：
   - 放弃几何不可行的单段单调圆弧，改用 **两段反向转弯 `LAFAN1` 步行窗口平滑级联（S-Curve Walk）**（先向目标平面法线一侧斜向跨步切入法线走廊，再反向转正对准箱体平面汇入 `clean_cores` 的 `omni[0]`），全程满足静态箱体 OBB 安全间隙 $\ge 0.05\text{ m}$ 与双足零滑步门禁。
2. **统一训练与验收距离分布**：
   - 由于近距离（如 `0.65 m`，前棱距身体仅 `~0.43 m`）缺乏走 S 形步态绕行的物理空间，统一将斜角增广起点与 P4 标准验收距离设定在 **$d \in [0.95, 1.50]\text{ m}$** 区间（初始躯干朝向箱心偏角 $\le 15^\circ$，箱体相对视线偏航角覆盖 $\pm [25^\circ, 45^\circ]$）。
3. **明确全量统一附加减速归零收尾（消除新旧标签混杂）**：
   - 明确选择**对全部轨迹（原 177 条 + 新增约 90 条 S 形绕行轨迹，共约 267 条）统一附加 `30~40` 帧五次多项式减速归零站定尾段**（末帧根节点线/角速度严格为 `0`），避免旧截断轨迹与新减速轨迹标签混杂。

#### M3.2：复用 `refiner.pt` 重采 `rl_dataset_v4` + 级联热启动微调 `Tracker` 与 `Generator`
1. **Stage 6.2 全量重采（不重训 `Refiner`，约 40 分钟）**：因核心起升搬运段未变，直接用现有 `ckpts/refiner.pt` 对全部 ~267 条 `v4` 轨迹执行 Rollout（`--max_final_obj_err 0.08`）生成统一的 `rl_dataset_v4`。
2. **Stage 6.3 热启动微调 `Tracker`（800 轮，约 2.5 小时）**：从 `ckpts/tracker.pt`（`iter=3800`）热启动，`--finetune_reset_iter --max_iterations 801 --policy_lr 1e-4 --explore_std_scale 0.45 --residual_rate_weight 0.30 --residual_jerk_weight 0.35 --bc_coef 0.15 --bc_anneal_iters 500`。
3. **Stage 6.4 & 6.5**：串联 **模块 M2** 清洗重标定并热启动微调 `Generator` 70 轮（约 55 分钟）。

---

## 五、分阶段可执行参考命令与修订版量化验收 KPI

> [!IMPORTANT]
> 下列命令中属于 Phase 0 / II / III 待新增的脚本与参数（如 `eval_benchmarks.py`、`--out_zarr_name`、`--hindsight_relabel`、`--zero_pad_vel`、`--prepend_stand_start`）已在第四章改动清单中逐一列明，将在方案确认、代码实现并通过本地单测后执行。

### 5.1 Windows 本地 PowerShell：Phase 0 / Phase I 标准多随机种子闭环评测
```powershell
cd D:\robot\rework\fusion
& "D:\anaconda\envs\DRL_env\python.exe" scripts/sim2sim/run_sim2sim.py `
  --task CarryBox `
  --mode autonomous `
  --tracker_ckpt outputs/CarryBox_sm_v3_palmgrasp_lafan_full/ckpts/tracker.pt `
  --generator_ckpt outputs/CarryBox_sm_v3_palmgrasp_lafan_full/ckpts/generator.ckpt `
  --motion_folder data/OmniCarryBox `
  --obj_pos 1.15 0.00 0.17 `
  --obj_quat 0.9239 0.0 0.0 0.3827 `
  --target_pos 1.85 0.00 0.17 `
  --target_quat 1.0 0.0 0.0 0.0 `
  --device cuda
```
- **命令作用**：在保护本地 `DRL_env` 环境不变的前提下，显式加载 `data/OmniCarryBox` 的 `0.31×0.31×0.34 m`（`0.6 kg`）真实纸箱，在与增广分布一致的距离（`1.15 m`）测试 $45^\circ$ 尖棱朝前场景。
- **关键参数含义**：`--motion_folder data/OmniCarryBox` 确保绑定正确箱体规格（`M1.1` 落地后即使省略该参数也会自动绑定）；`--obj_pos 1.15 0.00 0.17` 留出 S 形绕行步态空间；`--obj_quat 0.9239 0 0 0.3827` 为绕 Z 轴旋转 $45^\circ$。
- **预期结果**：Phase 0+I 落地后走路周期性跳变显著消除、放箱后平稳静立；Phase III 微调权重落地后自主走出 S 形曲线对正平面抱起箱子并精准放入目标框。

### 5.2 Google Colab Notebook Cell（`%%bash`）：Phase II 离线重构与 `Generator` 热启动微调
```bash
%%bash
export PYTHONPATH="/content/fusion:/content/fusion/source/sugar_rl:/content/fusion/source/sugar_il:${PYTHONPATH}"
cd /content/fusion

OUT_DIR="/content/fusion/outputs/CarryBox_sm_v3_palmgrasp_lafan_full"

# 1) 仅终局物理门禁 + HER 事后目标重标定 + end_padding 速度清零 + 静态起步帧 + normalizer 并集导出
/content/.venv_fusion/bin/python -u scripts/sugar_rl/process_tracker_rollout.py \
  --data_dir "${OUT_DIR}/rollout_datasets/tracker" \
  --out_zarr_name "il_dataset_her" \
  --hindsight_relabel \
  --zero_pad_vel \
  --prepend_stand_start \
  --base_generator_ckpt "${OUT_DIR}/ckpts/generator.ckpt" \
  --export_union_normalizer "${OUT_DIR}/logs/generator_her_ft/normalizer.pkl"

# 2) 热启动微调 Generator 60 轮（自动复用预导出的并集 normalizer.pkl）
/content/.venv_fusion/bin/python -u scripts/sugar_il/train.py \
  --config-name train_generator_workspace.yaml \
  task=CarryBox \
  use_target=True \
  supports_stand_start=True \
  num_epochs=61 \
  optimizer.lr=1e-4 \
  training.lr_warmup_steps=200 \
  training.resume=False \
  policy.start_ckpt_path="${OUT_DIR}/ckpts/generator.ckpt" \
  checkpoint.save_last_ckpt=True \
  dataloader.num_workers=4 \
  val_dataloader.num_workers=4 \
  log_path="${OUT_DIR}/logs/generator_her_ft" \
  dataset_path="${OUT_DIR}/rollout_datasets/tracker/il_dataset_her"
```
- **命令作用**：在不重训任何 RL 模型的前提下，对现有 8222 条 `raw_npz` 执行终局物理筛选、HER 重标定、收尾速度清零与静态起步扩充，并在兼容旧归一化尺度的保护下热启动微调 `Generator` 60 轮。
- **预期结果**：耗时约 50 分钟产出精修 `generator.ckpt`，消除系统性提前松手偏差与放后原地抖动，并支持静态站立直接发车。

### 5.3 修订版多随机种子量化验收指标（Acceptance KPIs）

所有指标均使用真实 `0.310 × 0.310 × 0.340 m`（`0.6 kg`）箱体，在固定评测集（**`10 clips × 5 seeds = 50 runs`**，P4 采用固定距离 $d = 1.15\text{ m}$ 下 **`6 angles × 5 seeds = 30 runs`**）上统计：

| 问题 | 定量测量口径（严格在锁存触发前采集 P2） | 当前基线表现 | Phase 0+I 目标（零训练） | Phase II/III 最终验收目标 |
| :---: | :--- | :---: | :---: | :---: |
| **P1 行走微抖** | 块切换边界 29D 关节跳变均值 `\|\|Δq_cmd\|\|`（剔除跌倒样本） | `0.31 ~ 0.76 rad`<br/>（边界/块内 `4.5~10×`） | **Phase 0 `<= 0.20 rad`**<br/>**Phase I `<= 0.12 rad`** | **`<= 0.12 rad`**<br/>（边界/块内 `<= 1.8×`） |
| **P2 放箱精度** | 箱体落稳瞬间（**锁存触发前**）距目标水平误差中位数 | `≈ 0.24 ~ 0.28 m` | 预期改善至 `~0.14 m` | **`<= 0.08 m`**（Phase II 达成） |
| **P3 放后原地抖** | 落稳 1.0 s 后关节速度范数中位数 `post_qvel` 及死锁率 | `3.84 ~ 6.02 rad/s` | **`<= 0.65 rad/s`**（锁存生效） | **无锁存裸跑亦 `<= 0.85 rad/s`**，死锁率 `0%` |
| **P4 斜角抓箱** | $d=1.15\text{ m}$ 下 `yaw ∈ {0°,15°,30°,45°,90°,135°}` × 5 seeds 成功抱起率 | `30°/45°/135°` 接近 `0%` | 对齐初值后巩固 `0°/90°` 基线 | **全角度总体 `>= 80%`**（`30°/45°` `>= 3/5`）（Phase III 达成） |
| **P5 搬箱/收尾稳态** | 50 runs 闭环全程不跌倒完成率 & 持箱俯仰角速度 RMS | 放箱后尾段易晃动/倾倒 | 消除块边界冲击诱发的跌倒 | **闭环不跌倒完成率较基线提升 `>= 20%`**，持箱俯仰角速度 RMS 下降 **`>= 25%`** |

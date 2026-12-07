#!/usr/bin/env bash
# =============================================================================
# Stage 8D-v2: tracker_stand_v2 精炼脚本（方案 A: 宇树官方橡胶假手 170 g 原生 URDF）
#
# 改进目标（相比 tracker_stand_ft.pt）：
#   1. 从 tracker_smooth_ft.pt（Clips 100% 不摔 / 0.139 rad 精度）干净热启动
#   2. 静站平脚惩罚 pen_flat + 支撑期参考平脚 flat_feet_weight=12.0（消除 8° 轻微踮脚/翘边）
#   3. 基于参考 pelvis_z 的直立高度门控 upright_gate + 温和 stand_still_weight=0.48 / ratio=0.12
#      （放开低姿弯腰放箱的救平衡小步，拉回 Clips 抗摔率）
#   4. 增强一/二阶残差消抖（rate=0.36, jerk=0.45, sway=0.10）
#   5. 因果一致 0~1 步（0~20 ms）BPTT 动作延迟随机化（action_delay_prob=0.50，提前适配真机通信延迟）
#
# 前置条件：
#   1. 已激活 yxm_fusion 环境并指定空闲 GPU，例如：
#        source /home/airsea/YXM/env.sh <空闲卡号>
#   2. 已确保以下权重位于 outputs/CarryBox_sm_v3_palmgrasp_lafan_full/ckpts/：
#        - refiner.pt
#        - tracker_smooth_ft.pt   (49 MB，热启动起点；不会覆盖旧 tracker_stand_ft.pt)
#
# 用法（服务器必须通过 trainreg 认证入口启动，保持 trainreg 为父进程）：
#   cd /home/airsea/YXM/fusion
#   trainreg run -- bash scripts/server/train_tracker_stand_v2.sh
#
# 可选环境变量覆盖（配合 trainreg 使用 env 传入）：
#   trainreg run -- env TRK_ENVS=4096 bash scripts/server/train_tracker_stand_v2.sh
#   TRK_ENVS=8192           并行环境数（RTX 4090 48GB 推荐 8192；显存紧张可降为 4096）
#   TRK_ITERS=601           微调总轮数（产出 model_0.pt ~ model_600.pt）
#   SAVE_INTERVAL=100       存盘间隔（支持 --auto_resume 断点续训）
#   ROLLOUT_ENVS=2048       若缺少 rl_dataset 时 Stage 6.2 采样环境数
#   FORCE_REBUILD_RL=1      强制重跑 Stage 6.2
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_DIR}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "[ERROR] 请先指定空闲 GPU 再运行！先执行 nvidia-smi 查看空闲卡，然后运行："
    echo "        export CUDA_VISIBLE_DEVICES=<空闲卡号>   # 或 source ~/YXM/env.sh <空闲卡号>"
    exit 1
fi

export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/source/sugar_rl:${REPO_DIR}/source/sugar_il${PYTHONPATH:+:${PYTHONPATH}}"
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PRIVACY_CONSENT=Y

TASK_NAME="${TASK_NAME:-CarryBox}"
EXP_NAME="${EXP_NAME:-sm_v3_palmgrasp_lafan_full}"
RAW_MOTION_DIR="${RAW_MOTION_DIR:-data/OmniCarryBox}"

TRK_ITERS="${TRK_ITERS:-601}"
LAST_ITER=$((TRK_ITERS - 1))
SAVE_INTERVAL="${SAVE_INTERVAL:-100}"
TRK_ENVS="${TRK_ENVS:-8192}"
TRK_WM_BS="${TRK_WM_BS:-4096}"
TRK_POL_BS="${TRK_POL_BS:-2048}"
HORIZON="${HORIZON:-32}"
ROLLOUT_ENVS="${ROLLOUT_ENVS:-2048}"

# tracker_stand_v2 核心超参（均可通过环境变量覆写）
STAND_STILL_RATIO="${STAND_STILL_RATIO:-0.12}"
STAND_STILL_WEIGHT="${STAND_STILL_WEIGHT:-0.48}"
FLAT_FEET_WEIGHT="${FLAT_FEET_WEIGHT:-12.0}"
ACTION_DELAY_PROB="${ACTION_DELAY_PROB:-0.50}"
RES_RATE_WEIGHT="${RES_RATE_WEIGHT:-0.36}"
RES_JERK_WEIGHT="${RES_JERK_WEIGHT:-0.45}"
TORSO_SWAY_WEIGHT="${TORSO_SWAY_WEIGHT:-0.10}"
POLICY_LR="${POLICY_LR:-8e-5}"
EXPLORE_STD_SCALE="${EXPLORE_STD_SCALE:-0.38}"
CMD_NOISE_SCALE="${CMD_NOISE_SCALE:-2.5}"
BC_COEF="${BC_COEF:-0.25}"
BC_ANNEAL_ITERS="${BC_ANNEAL_ITERS:-300}"

OUT_DIR="${REPO_DIR}/outputs/${TASK_NAME}_${EXP_NAME}"
CKPT_DIR="${OUT_DIR}/ckpts"
LOG_ROOT="${OUT_DIR}/logs"
mkdir -p "${CKPT_DIR}" "${LOG_ROOT}"

REFINER_CKPT="${CKPT_DIR}/refiner.pt"
START_TRK_CKPT="${START_TRK_CKPT:-${CKPT_DIR}/tracker_smooth_ft.pt}"
TRK_V2_LOG="${LOG_ROOT}/tracker_stand_v2"
TRK_V2_OUT="${CKPT_DIR}/tracker_stand_v2.pt"
mkdir -p "${TRK_V2_LOG}"

# 1. 启动前严格检查资产与起点权重
for req in \
    "${REPO_DIR}/descriptions/robots/g1/g1_29dof_rev_1_0_with_rubber_hand.urdf" \
    "${REPO_DIR}/${RAW_MOTION_DIR}/box_spec.json" \
    "${REPO_DIR}/${RAW_MOTION_DIR}/obj_aligned.usda" \
    "${REFINER_CKPT}" \
    "${START_TRK_CKPT}"; do
    if [[ ! -f "${req}" ]]; then
        echo "[ERROR] 缺少必需文件: ${req}"
        if [[ "${req}" == "${START_TRK_CKPT}" ]]; then
            echo "        请先从本地上传 tracker_smooth_ft.pt 到 ${CKPT_DIR}/"
        fi
        exit 1
    fi
done

run_isaac_stage() {
    local expected_path="$1"
    shift
    set +e
    "$@"
    local rc=$?
    set -e
    if [[ ${rc} -ne 0 ]]; then
        if [[ ( ${rc} -eq 139 || ${rc} -eq 245 ) ]] && { [[ -f "${expected_path}" ]] || { [[ -d "${expected_path}" ]] && find "${expected_path}" -name "*.npz" -print -quit | grep -q .; }; }; then
            echo "[WARN] Isaac Sim 退出析构返回码 ${rc}，目标产物 '${expected_path}' 已生成，继续..."
        else
            echo "[ERROR] 命令执行失败 (exit=${rc})"
            exit ${rc}
        fi
    fi
}

echo "================================================================"
echo "[tracker_stand_v2] GPU=${CUDA_VISIBLE_DEVICES} | python=$(which python)"
echo "  START_CKPT        = ${START_TRK_CKPT}"
echo "  OUT_CKPT          = ${TRK_V2_OUT}"
echo "  TRK_ENVS/ITERS    = ${TRK_ENVS} / ${TRK_ITERS} (H=${HORIZON})"
echo "  stand_still       = ratio=${STAND_STILL_RATIO}, weight=${STAND_STILL_WEIGHT}"
echo "  flat_feet_weight  = ${FLAT_FEET_WEIGHT}"
echo "  action_delay_prob = ${ACTION_DELAY_PROB} (0~1 step = 0~20 ms)"
echo "  smoothness        = rate=${RES_RATE_WEIGHT}, jerk=${RES_JERK_WEIGHT}, sway=${TORSO_SWAY_WEIGHT}"
echo "  lr / explore / bc = ${POLICY_LR} / ${EXPLORE_STD_SCALE} / ${BC_COEF} (anneal ${BC_ANNEAL_ITERS})"
echo "================================================================"

# -----------------------------------------------------------------------------
# Step 1: 复用或生成 Stage 6.2 rl_dataset（若已存在则跳过）
# -----------------------------------------------------------------------------
REF_ROOT="${OUT_DIR}/rollout_datasets/refiner"
REF_RAW="${REF_ROOT}/raw_npz"
REF_RL="${REF_ROOT}/rl_dataset"

if [[ "${FORCE_REBUILD_RL:-0}" == "1" ]]; then
    rm -rf "${REF_ROOT}"
fi

if [[ -d "${REF_RL}" ]] && find "${REF_RL}" -name "*.npz" -print -quit | grep -q .; then
    echo "[跳过 Stage 6.2] 已存在 ${REF_RL} (如需重跑请设 FORCE_REBUILD_RL=1)"
else
    echo ">>> [1/2] 运行 Stage 6.2: Refiner Rollout -> rl_dataset ..."
    mkdir -p "${REF_RAW}"
    run_isaac_stage "${REF_RAW}" \
        python -u scripts/supermimic/play.py \
        --task "Sugar-G129dof-${TASK_NAME}-Refiner-Rollout" \
        --num_envs "${ROLLOUT_ENVS}" \
        --checkpoint "${REFINER_CKPT}" \
        --rollout_dir "${REF_RAW}" \
        --motion_folder "${RAW_MOTION_DIR}" \
        --headless 2>&1 | tee -a "${LOG_ROOT}/refiner_rollout_v2.log"

    python -u scripts/sugar_rl/process_refiner_rollout.py \
        --data_dir "${REF_ROOT}" \
        --task_name "${TASK_NAME}" \
        --ref_dir "${RAW_MOTION_DIR}" \
        --max_final_obj_err 0.08 2>&1 | tee -a "${LOG_ROOT}/refiner_process_v2.log"

    RL_CNT=$(find "${REF_RL}" -name "*.npz" | wc -l)
    echo "[Stage 6.2 完成] rl_dataset 轨迹文件数: ${RL_CNT}"
    [[ "${RL_CNT}" -gt 0 ]] || { echo "[ERROR] rl_dataset 为空！"; exit 1; }
fi

# -----------------------------------------------------------------------------
# Step 2: 热启动训练 tracker_stand_v2（支持 --auto_resume 断点续训）
# -----------------------------------------------------------------------------
EXPECTED_CKPT="${TRK_V2_LOG}/model_${LAST_ITER}.pt"
echo ">>> [2/2] 启动 tracker_stand_v2 微调 -> ${TRK_V2_LOG} ..."
run_isaac_stage "${EXPECTED_CKPT}" \
    python -u scripts/supermimic/train.py \
    --task "Sugar-G129dof-${TASK_NAME}-Tracker" \
    --num_envs "${TRK_ENVS}" \
    --horizon "${HORIZON}" \
    --wm_updates 8 \
    --wm_warmup_iters 3 \
    --wm_batch_size "${TRK_WM_BS}" \
    --policy_batch_size "${TRK_POL_BS}" \
    --teacher_ckpt "${REFINER_CKPT}" \
    --motion_folder "${REF_RL}" \
    --teacher_motion_folder "${RAW_MOTION_DIR}" \
    --resume_ckpt "${START_TRK_CKPT}" \
    --finetune_reset_iter \
    --max_iterations "${TRK_ITERS}" \
    --save_interval "${SAVE_INTERVAL}" \
    --policy_lr "${POLICY_LR}" \
    --explore_std_scale "${EXPLORE_STD_SCALE}" \
    --residual_rate_weight "${RES_RATE_WEIGHT}" \
    --residual_jerk_weight "${RES_JERK_WEIGHT}" \
    --torso_sway_weight "${TORSO_SWAY_WEIGHT}" \
    --stand_still_ratio "${STAND_STILL_RATIO}" \
    --stand_still_weight "${STAND_STILL_WEIGHT}" \
    --flat_feet_weight "${FLAT_FEET_WEIGHT}" \
    --action_delay_prob "${ACTION_DELAY_PROB}" \
    --cmd_noise_scale "${CMD_NOISE_SCALE}" \
    --bc_coef "${BC_COEF}" \
    --bc_anneal_iters "${BC_ANNEAL_ITERS}" \
    --compile \
    --compile_mode default \
    --log_dir "${TRK_V2_LOG}" \
    --auto_resume \
    --headless 2>&1 | tee -a "${TRK_V2_LOG}/train_tracker_stand_v2.log"

[[ -f "${EXPECTED_CKPT}" ]] || { echo "[ERROR] 未找到最终权重 ${EXPECTED_CKPT}！"; exit 1; }
cp -f "${EXPECTED_CKPT}" "${TRK_V2_OUT}"
echo "================================================================"
echo "[ALL DONE] 已导出 tracker_stand_v2 -> ${TRK_V2_OUT}"
echo "           (来源: ${EXPECTED_CKPT}；原 tracker_smooth_ft.pt 与 tracker_stand_ft.pt 均未覆盖)"
echo "================================================================"

#!/usr/bin/env bash
# =============================================================================
# Stage 8B-v2: 温和版 generator_54d_v2 训练脚本（与 tracker_stand_v2.pt 节奏对齐）
#
# 流程：复用/生成 rl_dataset -> 用 tracker_stand_v2.pt 重采 tracker_v2/raw_npz
#       -> HER + 零速尾段 + 因果起步 + 0.999 分位数并集 normalizer
#       -> 温和超参 54D+EMA 微调 60 轮 -> 导出 ckpts/generator_54d_v2.ckpt
#
# 相比旧 generator_54d_prec_ft.ckpt 的回调（解决 Oblique 暴跌与死锁）：
#   - last_action_drop_prob : 0.40 -> 0.15（54D 无 proprio，保留步态相位同时破捷径）
#   - last_action_noise_std : 0.04 -> 0.015（温和抗漂移，避免动作过噪）
#   - terminal_upsample     : 24/3 -> 16/2（避免过度稀释起步/转身/斜角接近样本）
#   - num_epochs            : 81   -> 61（防末段过拟合）
#   - normalizer_quantile   : 1.0  -> 0.999（防止个别甩尾极值拉宽 yaw 角速度尺度）
#   - 独立目录 rollout_datasets/tracker_v2 与 logs/generator_54d_v2，不覆盖任何旧权重
#
# 前置条件：
#   1. 先开 tmux，再激活 yxm_fusion 并绑定空闲 GPU：
#        tmux new -s yxm_gen_v2
#        source /home/airsea/YXM/env.sh <空闲卡号>
#   2. 确认 outputs/CarryBox_sm_v3_palmgrasp_lafan_full/ckpts/ 下存在：
#        - refiner.pt
#        - tracker_stand_v2.pt
#        - generator.ckpt
#
# 用法（服务器必须通过 trainreg 认证入口启动，保持 trainreg 为父进程）：
#   cd /home/airsea/YXM/fusion
#   trainreg run -- bash scripts/server/train_generator_54d_v2.sh
#
# 可选环境变量覆盖：
#   trainreg run -- env ROLLOUT_ENVS=1024 bash scripts/server/train_generator_54d_v2.sh
#   ROLLOUT_ENVS=2048         并行采样环境数（RTX 4090 48GB 推荐 2048）
#   IL_WORKERS=8              Diffusion DataLoader 进程数
#   NUM_EPOCHS=61             微调总轮数（产出 epoch=0..60.ckpt）
#   FORCE_REBUILD_RL=1        强制重跑 Stage 6.2
#   FORCE_REROLLOUT_64=1      强制重跑 Stage 6.4 (tracker_v2)
#   FORCE_REBUILD_HER=1       强制重建 il_dataset_her_54d_v2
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
ROLLOUT_ENVS="${ROLLOUT_ENVS:-2048}"
IL_WORKERS="${IL_WORKERS:-8}"
NUM_EPOCHS="${NUM_EPOCHS:-61}"
LAST_EPOCH=$((NUM_EPOCHS - 1))

# 温和超参（均可通过环境变量覆写）
LAST_ACT_DROP="${LAST_ACT_DROP:-0.15}"
LAST_ACT_NOISE="${LAST_ACT_NOISE:-0.015}"
TERM_UP_STEPS="${TERM_UP_STEPS:-16}"
TERM_UP_FACTOR="${TERM_UP_FACTOR:-2}"
NORM_QUANTILE="${NORM_QUANTILE:-0.999}"
GEN_LR="${GEN_LR:-1e-4}"
LR_WARMUP="${LR_WARMUP:-200}"

OUT_DIR="${REPO_DIR}/outputs/${TASK_NAME}_${EXP_NAME}"
CKPT_DIR="${OUT_DIR}/ckpts"
LOG_ROOT="${OUT_DIR}/logs"
mkdir -p "${CKPT_DIR}" "${LOG_ROOT}"

REFINER_CKPT="${CKPT_DIR}/refiner.pt"
TRACKER_CKPT="${TRACKER_CKPT:-${CKPT_DIR}/tracker_stand_v2.pt}"
GENERATOR_CKPT="${GENERATOR_CKPT:-${CKPT_DIR}/generator.ckpt}"

for req in \
    "${REPO_DIR}/descriptions/robots/g1/g1_29dof_rev_1_0_with_rubber_hand.urdf" \
    "${REPO_DIR}/${RAW_MOTION_DIR}/box_spec.json" \
    "${REPO_DIR}/${RAW_MOTION_DIR}/obj_aligned.usda" \
    "${REFINER_CKPT}" \
    "${TRACKER_CKPT}" \
    "${GENERATOR_CKPT}"; do
    if [[ ! -f "${req}" ]]; then
        echo "[ERROR] 缺少必需文件: ${req}"
        exit 1
    fi
done

run_isaac_stage() {
    local expected_dir="$1"
    shift
    set +e
    "$@"
    local rc=$?
    set -e
    if [[ ${rc} -ne 0 ]]; then
        if [[ ( ${rc} -eq 139 || ${rc} -eq 245 ) && -d "${expected_dir}" ]] && find "${expected_dir}" -name "*.npz" -print -quit | grep -q .; then
            echo "[WARN] Isaac Sim 退出析构返回码 ${rc}，目标目录 '${expected_dir}' 已有 .npz 产物，继续下一步..."
        else
            echo "[ERROR] 命令执行失败 (exit=${rc})"
            exit ${rc}
        fi
    fi
}

echo "================================================================"
echo "[generator_54d_v2] GPU=${CUDA_VISIBLE_DEVICES} | python=$(which python)"
echo "  TRACKER_CKPT      = ${TRACKER_CKPT}"
echo "  BASE_GEN_CKPT     = ${GENERATOR_CKPT}"
echo "  ROLLOUT_ENVS      = ${ROLLOUT_ENVS} | IL_WORKERS=${IL_WORKERS} | NUM_EPOCHS=${NUM_EPOCHS}"
echo "  drop / noise      = ${LAST_ACT_DROP} / ${LAST_ACT_NOISE}"
echo "  terminal_upsample = steps=${TERM_UP_STEPS}, factor=${TERM_UP_FACTOR}"
echo "  norm_quantile     = ${NORM_QUANTILE} | lr=${GEN_LR} (warmup=${LR_WARMUP})"
echo "================================================================"

# -----------------------------------------------------------------------------
# Step 1: 复用或生成 Stage 6.2 rl_dataset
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
    echo ">>> [1/3] 运行 Stage 6.2: Refiner Rollout -> rl_dataset ..."
    mkdir -p "${REF_RAW}"
    run_isaac_stage "${REF_RAW}" \
        python -u scripts/supermimic/play.py \
        --task "Sugar-G129dof-${TASK_NAME}-Refiner-Rollout" \
        --num_envs "${ROLLOUT_ENVS}" \
        --checkpoint "${REFINER_CKPT}" \
        --rollout_dir "${REF_RAW}" \
        --motion_folder "${RAW_MOTION_DIR}" \
        --headless 2>&1 | tee -a "${LOG_ROOT}/refiner_rollout_gen_v2.log"

    python -u scripts/sugar_rl/process_refiner_rollout.py \
        --data_dir "${REF_ROOT}" \
        --task_name "${TASK_NAME}" \
        --ref_dir "${RAW_MOTION_DIR}" \
        --max_final_obj_err 0.08 2>&1 | tee -a "${LOG_ROOT}/refiner_process_gen_v2.log"

    RL_CNT=$(find "${REF_RL}" -name "*.npz" | wc -l)
    echo "[Stage 6.2 完成] rl_dataset 轨迹文件数: ${RL_CNT}"
    [[ "${RL_CNT}" -gt 0 ]] || { echo "[ERROR] rl_dataset 为空！"; exit 1; }
fi

# -----------------------------------------------------------------------------
# Step 2: 用 tracker_stand_v2.pt 采样独立目录 tracker_v2/raw_npz（约 2~3 分钟）
# -----------------------------------------------------------------------------
TRK_ROOT="${OUT_DIR}/rollout_datasets/tracker_v2"
TRK_RAW="${TRK_ROOT}/raw_npz"

if [[ "${FORCE_REROLLOUT_64:-0}" == "1" ]]; then
    rm -rf "${TRK_RAW}"
fi

if [[ -d "${TRK_RAW}" ]] && find "${TRK_RAW}" -name "*.npz" -print -quit | grep -q .; then
    echo "[跳过 Stage 6.4] 已存在 ${TRK_RAW} (如需重采请设 FORCE_REROLLOUT_64=1)"
else
    echo ">>> [2/3] 运行 Stage 6.4: Tracker Rollout (${TRACKER_CKPT}) -> ${TRK_RAW} ..."
    mkdir -p "${TRK_RAW}"
    run_isaac_stage "${TRK_RAW}" \
        python -u scripts/supermimic/play.py \
        --task "Sugar-G129dof-${TASK_NAME}-Tracker-Rollout" \
        --checkpoint "${TRACKER_CKPT}" \
        --num_envs "${ROLLOUT_ENVS}" \
        --rollout_dir "${TRK_RAW}" \
        --motion_folder "${REF_RL}" \
        --teacher_motion_folder "${RAW_MOTION_DIR}" \
        --teacher_ckpt "${REFINER_CKPT}" \
        --headless 2>&1 | tee -a "${LOG_ROOT}/tracker_v2_rollout_server.log"

    RAW_CNT=$(find "${TRK_RAW}" -name "*.npz" | wc -l)
    echo "[Stage 6.4 完成] tracker_v2/raw_npz 轨迹数: ${RAW_CNT}"
    [[ "${RAW_CNT}" -gt 0 ]] || { echo "[ERROR] tracker_v2/raw_npz 为空！"; exit 1; }
fi

# -----------------------------------------------------------------------------
# Step 3: 打包 HER + 0.999 分位数并集 normalizer + 温和 54D+EMA 微调（约 20~25 分钟）
# -----------------------------------------------------------------------------
HER_ZARR_NAME="il_dataset_her_54d_v2"
HER_DATASET_DIR="${TRK_ROOT}/${HER_ZARR_NAME}"
HER_LOG_DIR="${LOG_ROOT}/generator_54d_v2"
HER_NORM_PKL="${HER_LOG_DIR}/normalizer.pkl"
HER_OUT_CKPT="${CKPT_DIR}/generator_54d_v2.ckpt"
mkdir -p "${HER_LOG_DIR}"

if [[ "${FORCE_REBUILD_HER:-0}" == "1" ]]; then
    rm -rf "${HER_DATASET_DIR}" "${HER_NORM_PKL}"
fi

if [[ -f "${HER_DATASET_DIR}/.zgroup" && -f "${HER_NORM_PKL}" ]]; then
    echo "[跳过 HER 打包] 已存在 ${HER_DATASET_DIR} 与 ${HER_NORM_PKL} (如需重建请设 FORCE_REBUILD_HER=1)"
else
    echo ">>> [3a/3] 打包 HER + 零速尾段 + 因果起步 + q=${NORM_QUANTILE} 并集 normalizer -> ${HER_DATASET_DIR} ..."
    python -u scripts/sugar_rl/process_tracker_rollout.py \
        --data_dir "${TRK_ROOT}" \
        --out_zarr_name "${HER_ZARR_NAME}" \
        --hindsight_relabel \
        --zero_pad_vel \
        --prepend_stand_start \
        --normalizer_quantile "${NORM_QUANTILE}" \
        --base_generator_ckpt "${GENERATOR_CKPT}" \
        --export_union_normalizer "${HER_NORM_PKL}" 2>&1 | tee -a "${LOG_ROOT}/her_process_54d_v2.log"
fi

if [[ -f "${HER_LOG_DIR}/checkpoints/latest.ckpt" ]]; then
    RESUME_FLAG="True"
    echo ">>> [3b/3] 检测到已有断点 latest.ckpt，自动断点续训至 num_epochs=${NUM_EPOCHS} ..."
else
    RESUME_FLAG="False"
    echo ">>> [3b/3] 从 ${GENERATOR_CKPT} 热启动训练温和 54D+EMA Generator (num_epochs=${NUM_EPOCHS}) ..."
fi

python -u scripts/sugar_il/train.py \
    --config-name train_generator_workspace.yaml \
    "task=${TASK_NAME}" \
    "use_target=True" \
    "supports_stand_start=True" \
    "use_proprio=False" \
    "training.use_ema=True" \
    "policy.last_action_drop_prob=${LAST_ACT_DROP}" \
    "policy.last_action_noise_std=${LAST_ACT_NOISE}" \
    "terminal_upsample_steps=${TERM_UP_STEPS}" \
    "terminal_upsample_factor=${TERM_UP_FACTOR}" \
    "num_epochs=${NUM_EPOCHS}" \
    "optimizer.lr=${GEN_LR}" \
    "training.lr_warmup_steps=${LR_WARMUP}" \
    "training.resume=${RESUME_FLAG}" \
    "policy.start_ckpt_path=${GENERATOR_CKPT}" \
    "checkpoint.save_last_ckpt=True" \
    "dataloader.num_workers=${IL_WORKERS}" \
    "val_dataloader.num_workers=${IL_WORKERS}" \
    "log_path=${HER_LOG_DIR}" \
    "dataset_path=${HER_DATASET_DIR}" 2>&1 | tee -a "${LOG_ROOT}/train_generator_54d_v2.log"

LATEST_EPOCH_CKPT="${HER_LOG_DIR}/epoch_checkpoints/epoch=${LAST_EPOCH}.ckpt"
if [[ ! -f "${LATEST_EPOCH_CKPT}" ]]; then
    LATEST_EPOCH_CKPT="$(ls -t "${HER_LOG_DIR}"/epoch_checkpoints/epoch=*.ckpt 2>/dev/null | head -n 1 || true)"
fi
[[ -f "${LATEST_EPOCH_CKPT}" ]] || { echo "[ERROR] 未找到 epoch checkpoint！"; exit 1; }

cp -f "${LATEST_EPOCH_CKPT}" "${HER_OUT_CKPT}"
echo "================================================================"
echo "[ALL DONE] 已导出 generator_54d_v2 -> ${HER_OUT_CKPT}"
echo "           (来源: ${LATEST_EPOCH_CKPT}；原 generator*.ckpt 均未覆盖)"
echo "================================================================"

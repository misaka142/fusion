#!/usr/bin/env bash
# =============================================================================
# 无缝衔接脚本：Stage 6.2 (rl_dataset) -> Stage 6.4 (tracker_stand_ft raw_npz)
#               -> Stage 8B (54D + EMA + 0.40 dropout + 3x 末段精定位 80 轮微调)
#
# 前置条件：
#   1. 已激活 yxm_fusion 环境并指定空闲 GPU，例如：
#        source /home/airsea/YXM/env.sh 2
#   2. 已将历史权重放入 outputs/CarryBox_sm_v3_palmgrasp_lafan_full/ckpts/：
#        - refiner.pt
#        - tracker_stand_ft.pt
#        - generator.ckpt
#
# 用法（服务器必须通过 trainreg 认证入口启动，保持 trainreg 为父进程）：
#   cd /home/airsea/YXM/fusion
#   trainreg run -- bash scripts/server/resume_stage8b_54d_prec.sh
#
# 可选环境变量覆盖（配合 trainreg 使用 env 传入）：
#   trainreg run -- env ROLLOUT_ENVS=1024 bash scripts/server/resume_stage8b_54d_prec.sh
#   ROLLOUT_ENVS=2048      并行采样环境数（4090 48GB 推荐 2048；若显存紧张可降为 1024）
#   IL_WORKERS=8           Diffusion Generator DataLoader 进程数
#   NUM_EPOCHS=81          微调总轮数（产出 epoch=0..80.ckpt）
#   FORCE_REBUILD_RL=1     强制重跑 Stage 6.2
#   FORCE_REROLLOUT_64=1   强制重跑 Stage 6.4
#   FORCE_REBUILD_HER=1    强制重新打包 il_dataset_her_54d_prec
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
NUM_EPOCHS="${NUM_EPOCHS:-81}"
LAST_EPOCH=$((NUM_EPOCHS - 1))

OUT_DIR="${REPO_DIR}/outputs/${TASK_NAME}_${EXP_NAME}"
CKPT_DIR="${OUT_DIR}/ckpts"
LOG_ROOT="${OUT_DIR}/logs"
mkdir -p "${CKPT_DIR}" "${LOG_ROOT}"

REFINER_CKPT="${CKPT_DIR}/refiner.pt"
TRACKER_CKPT="${CKPT_DIR}/tracker_stand_ft.pt"
GENERATOR_CKPT="${CKPT_DIR}/generator.ckpt"

# 1. 启动前严格检查资产与上传权重
for req in \
    "${REPO_DIR}/descriptions/robots/g1/g1_29dof_rev_1_0_with_rubber_hand.urdf" \
    "${REPO_DIR}/${RAW_MOTION_DIR}/box_spec.json" \
    "${REPO_DIR}/${RAW_MOTION_DIR}/obj_aligned.usda" \
    "${REFINER_CKPT}" \
    "${TRACKER_CKPT}" \
    "${GENERATOR_CKPT}"; do
    if [[ ! -f "${req}" ]]; then
        echo "[ERROR] 缺少必需文件: ${req}"
        echo "        请确认已从 Google Drive / 本地上传 refiner.pt、tracker_stand_ft.pt、generator.ckpt 至 ${CKPT_DIR}"
        exit 1
    fi
done

# Helper: 容忍 Isaac Sim 5.1 正常退出析构时的 139 (-11) 返回码（前提是产物目录存在且非空）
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
echo "[Config] GPU=${CUDA_VISIBLE_DEVICES} | python=$(which python)"
echo "         OUT_DIR=${OUT_DIR}"
echo "         ROLLOUT_ENVS=${ROLLOUT_ENVS} | IL_WORKERS=${IL_WORKERS} | NUM_EPOCHS=${NUM_EPOCHS}"
echo "================================================================"

# -----------------------------------------------------------------------------
# Step 1: Stage 6.2 — 用 refiner.pt 快速在本地 NVMe 生成 rl_dataset（约 1~2 分钟）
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
        --headless 2>&1 | tee -a "${LOG_ROOT}/refiner_rollout_server.log"

    python -u scripts/sugar_rl/process_refiner_rollout.py \
        --data_dir "${REF_ROOT}" \
        --task_name "${TASK_NAME}" \
        --ref_dir "${RAW_MOTION_DIR}" \
        --max_final_obj_err 0.08 2>&1 | tee -a "${LOG_ROOT}/refiner_process_server.log"

    RL_CNT=$(find "${REF_RL}" -name "*.npz" | wc -l)
    echo "[Stage 6.2 完成] rl_dataset 轨迹文件数: ${RL_CNT}"
    [[ "${RL_CNT}" -gt 0 ]] || { echo "[ERROR] rl_dataset 为空！"; exit 1; }
fi

# -----------------------------------------------------------------------------
# Step 2: Stage 6.4 — 用 tracker_stand_ft.pt 采样 tracker/raw_npz（约 2~3 分钟）
# -----------------------------------------------------------------------------
TRK_ROOT="${OUT_DIR}/rollout_datasets/tracker"
TRK_RAW="${TRK_ROOT}/raw_npz"

if [[ "${FORCE_REROLLOUT_64:-0}" == "1" ]]; then
    rm -rf "${TRK_RAW}"
fi

if [[ -d "${TRK_RAW}" ]] && find "${TRK_RAW}" -name "*.npz" -print -quit | grep -q .; then
    echo "[跳过 Stage 6.4] 已存在 ${TRK_RAW} (如需重采请设 FORCE_REROLLOUT_64=1)"
else
    echo ">>> [2/3] 运行 Stage 6.4: Tracker Rollout (使用 ${TRACKER_CKPT}) -> raw_npz ..."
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
        --headless 2>&1 | tee -a "${LOG_ROOT}/tracker_rollout_server.log"

    RAW_CNT=$(find "${TRK_RAW}" -name "*.npz" | wc -l)
    echo "[Stage 6.4 完成] tracker/raw_npz 轨迹数: ${RAW_CNT}"
    [[ "${RAW_CNT}" -gt 0 ]] || { echo "[ERROR] tracker/raw_npz 为空！"; exit 1; }
fi

# -----------------------------------------------------------------------------
# Step 3: Stage 8B — 打包 HER 数据集 + 54D 高精度破捷径微调（约 20~30 分钟）
# -----------------------------------------------------------------------------
HER_ZARR_NAME="il_dataset_her_54d_prec"
HER_DATASET_DIR="${TRK_ROOT}/${HER_ZARR_NAME}"
HER_LOG_DIR="${LOG_ROOT}/generator_54d_prec_ft"
HER_NORM_PKL="${HER_LOG_DIR}/normalizer.pkl"
HER_OUT_CKPT="${CKPT_DIR}/generator_54d_prec_ft.ckpt"
mkdir -p "${HER_LOG_DIR}"

if [[ "${FORCE_REBUILD_HER:-0}" == "1" ]]; then
    rm -rf "${HER_DATASET_DIR}" "${HER_NORM_PKL}"
fi

if [[ -f "${HER_DATASET_DIR}/.zgroup" && -f "${HER_NORM_PKL}" ]]; then
    echo "[跳过 HER 打包] 已存在 ${HER_DATASET_DIR} 与 ${HER_NORM_PKL} (如需重建请设 FORCE_REBUILD_HER=1)"
else
    echo ">>> [3a/3] 打包 HER + 10帧零速尾段 + 因果起步数据集 -> ${HER_DATASET_DIR} ..."
    python -u scripts/sugar_rl/process_tracker_rollout.py \
        --data_dir "${TRK_ROOT}" \
        --out_zarr_name "${HER_ZARR_NAME}" \
        --hindsight_relabel \
        --zero_pad_vel \
        --prepend_stand_start \
        --base_generator_ckpt "${GENERATOR_CKPT}" \
        --export_union_normalizer "${HER_NORM_PKL}" 2>&1 | tee -a "${LOG_ROOT}/her_process_54d_prec.log"
fi

# 若中断过且存在 latest.ckpt，则自动续训；否则从 generator.ckpt 热启动
if [[ -f "${HER_LOG_DIR}/checkpoints/latest.ckpt" ]]; then
    RESUME_FLAG="True"
    echo ">>> [3b/3] 检测到已有断点 latest.ckpt，自动断点续训至 num_epochs=${NUM_EPOCHS} ..."
else
    RESUME_FLAG="False"
    echo ">>> [3b/3] 从 ${GENERATOR_CKPT} 热启动训练 54D+EMA 高精度 Generator (num_epochs=${NUM_EPOCHS}) ..."
fi

python -u scripts/sugar_il/train.py \
    --config-name train_generator_workspace.yaml \
    "task=${TASK_NAME}" \
    "use_target=True" \
    "supports_stand_start=True" \
    "use_proprio=False" \
    "training.use_ema=True" \
    "policy.last_action_drop_prob=0.40" \
    "policy.last_action_noise_std=0.04" \
    "terminal_upsample_steps=24" \
    "terminal_upsample_factor=3" \
    "num_epochs=${NUM_EPOCHS}" \
    "optimizer.lr=1e-4" \
    "training.lr_warmup_steps=200" \
    "training.resume=${RESUME_FLAG}" \
    "policy.start_ckpt_path=${GENERATOR_CKPT}" \
    "checkpoint.save_last_ckpt=True" \
    "dataloader.num_workers=${IL_WORKERS}" \
    "val_dataloader.num_workers=${IL_WORKERS}" \
    "log_path=${HER_LOG_DIR}" \
    "dataset_path=${HER_DATASET_DIR}" 2>&1 | tee -a "${LOG_ROOT}/train_generator_54d_prec_ft.log"

LATEST_EPOCH_CKPT="${HER_LOG_DIR}/epoch_checkpoints/epoch=${LAST_EPOCH}.ckpt"
if [[ ! -f "${LATEST_EPOCH_CKPT}" ]]; then
    LATEST_EPOCH_CKPT="$(ls -t "${HER_LOG_DIR}"/epoch_checkpoints/epoch=*.ckpt 2>/dev/null | head -n 1 || true)"
fi
[[ -f "${LATEST_EPOCH_CKPT}" ]] || { echo "[ERROR] 未找到 epoch checkpoint！"; exit 1; }

cp -f "${LATEST_EPOCH_CKPT}" "${HER_OUT_CKPT}"
echo "================================================================"
echo "[ALL DONE] 已成功导出最终权重: ${HER_OUT_CKPT}"
echo "           (来源: ${LATEST_EPOCH_CKPT})"
echo "================================================================"

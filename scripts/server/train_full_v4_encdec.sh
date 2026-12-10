#!/usr/bin/env bash
# =============================================================================
# SuperMimic v3 (Enc-Dec Dual-Stream + Semi-Implicit Euler WM) 一键全流水线训练脚本
#
# 自动串联完整 5 阶段（输出至独立目录 outputs/CarryBox_sm_v4_encdec，绝不覆盖既有固定权重）：
#   - Stage 0: 参考数据集免训练物理可行性快速体检（输出 audit_raw_dataset.json）
#   - Stage 1: 从头训练论文全尺寸双流 Refiner (890-D -> 656+234, PartyMimic 1024x3 0.625梯形积分 WM + Muon + EMA)
#   - Stage 2: Refiner Rollout 采样 + 终局落点过滤 (< 0.08m) -> 生成物理可行 rl_dataset
#   - Stage 3: 热启动继承 Stage 1 World Model + 因果 0/20/40ms 动作延迟 BPTT + BC 退火至 0 训练双流 Tracker
#   - Stage 4: Tracker Rollout 采样 + 终局物理门禁 + HER 重标定 + 0.999 分位数 normalizer 打包 Zarr 数据集
#   - Stage 5: 训练/微调配套 54D+EMA Diffusion Command Generator -> 导出 generator_54d_v4.ckpt
#
# 支持中途无损断点续接：
#   - 已完成的阶段产物存在时自动跳过；未完成的阶段通过 --auto_resume / latest.ckpt 自动从最新断点续训。
#
# 服务器标准启动方式（在 tmux 会话中先激活环境并绑定 1 张或 2 张空闲 GPU，再经 trainreg 认证启动一次即可跑完全流程）：
#   tmux new -s yxm_v4_full
#   source /home/airsea/YXM/env.sh <空闲GPU号>          # 单卡示例: source /home/airsea/YXM/env.sh 2
#   source /home/airsea/YXM/env.sh <GPU_A>,<GPU_B>      # 双卡流水线示例: source /home/airsea/YXM/env.sh 2,3 (自动开启 Stage 1/3 --pipeline + Stage 5 双卡 DDP)
#   cd /home/airsea/YXM/fusion
#   trainreg run -- bash scripts/server/train_full_v4_encdec.sh
#
# 常用可选环境变量覆写（配合 trainreg 使用 env 传入）：
#   trainreg run -- env REF_ITERS=3001 TRK_ITERS=5001 bash scripts/server/train_full_v4_encdec.sh
#   PIPELINE=0/1                   双卡异步 Actor-Learner 开关（检测到 >=2 张可见 GPU 时默认自动设为 1）
#   IL_NUM_GPUS=<N>                Stage 5 Generator 并行 GPU 数（默认等于可见 GPU 数，>=2 时自动走 accelerate multi_gpu）
#   EXP_NAME=sm_v4_encdec          实验名称后缀（输出目录为 outputs/${TASK_NAME}_${EXP_NAME}）
#   RAW_MOTION_DIR=data/OmniCarryBox  原始参考轨迹目录
#   REF_ENVS=2048 / TRK_ENVS=2048  Stage 1 / Stage 3 并行环境数（RTX 4090 48GB 推荐 2048~4096）
#   REF_ITERS=3001 / TRK_ITERS=5001  Refiner / Tracker 总训练迭代轮数
#   ROLLOUT_ENVS=2048              Stage 2 / Stage 4 并行 Rollout 采样环境数
#   SKIP_GENERATOR=0               设为 1 则仅训完 Refiner + Tracker 后结束，跳过 Stage 4~5 Generator
#   GEN_FROM_SCRATCH=0             设为 1 则不加载旧 generator.ckpt 底座，从零训练 54D+EMA Generator
#   REF_EXTRA_ARGS="" / TRK_EXTRA_ARGS=""  向 Stage 1 / Stage 3 train.py 原样追加额外 CLI 参数
#   FORCE_RETRAIN_REFINER=1 / FORCE_REBUILD_RL=1 / FORCE_RETRAIN_TRACKER=1 / FORCE_REBUILD_IL=1
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_DIR}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "[ERROR] 请先指定空闲 GPU 再启动！先运行 nvidia-smi 查看空闲卡，然后执行："
    echo "        source /home/airsea/YXM/env.sh <空闲GPU号>          # 单卡（如 2）"
    echo "        source /home/airsea/YXM/env.sh <GPU_A>,<GPU_B>      # 双卡异步流水线（如 2,3）"
    exit 1
fi

IFS=',' read -r -a _RAW_GPU_ARR <<< "${CUDA_VISIBLE_DEVICES}"
VISIBLE_GPU_ARR=()
for _g in "${_RAW_GPU_ARR[@]}"; do
    _g_trim="${_g//[[:space:]]/}"
    if [[ -n "${_g_trim}" ]]; then
        VISIBLE_GPU_ARR+=("${_g_trim}")
    fi
done
NUM_VISIBLE_GPUS="${#VISIBLE_GPU_ARR[@]}"
if [[ "${NUM_VISIBLE_GPUS}" -eq 0 ]]; then
    echo "[ERROR] CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}' 未包含有效 GPU 编号！"
    exit 1
fi
PRIMARY_GPU="${VISIBLE_GPU_ARR[0]}"
if [[ -z "${PIPELINE:-}" ]]; then
    if [[ "${NUM_VISIBLE_GPUS}" -ge 2 ]]; then
        PIPELINE="1"
    else
        PIPELINE="0"
    fi
fi
PIPELINE_ARGS=()
if [[ "${PIPELINE}" == "1" ]]; then
    PIPELINE_ARGS=(--pipeline)
fi
IL_NUM_GPUS="${IL_NUM_GPUS:-${NUM_VISIBLE_GPUS}}"

export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/source/sugar_rl:${REPO_DIR}/source/sugar_il${PYTHONPATH:+:${PYTHONPATH}}"
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PRIVACY_CONSENT=Y

# -----------------------------------------------------------------------------
# 全局与各阶段超参数配置（均支持外部 env 覆写）
# -----------------------------------------------------------------------------
TASK_NAME="${TASK_NAME:-CarryBox}"
EXP_NAME="${EXP_NAME:-sm_v4_encdec}"
if [[ -z "${RAW_MOTION_DIR:-}" ]]; then
    if [[ "${TASK_NAME}" == "CarryBox" && -d "${REPO_DIR}/data/CarryBoxUnified_Steered" ]]; then
        RAW_MOTION_DIR="data/CarryBoxUnified_Steered"
    elif [[ "${TASK_NAME}" == "CarryBox" && -d "${REPO_DIR}/data/CarryBoxUnified" ]]; then
        RAW_MOTION_DIR="data/CarryBoxUnified"
    elif [[ "${TASK_NAME}" == "CarryBox" && -d "${REPO_DIR}/data/OmniCarryBox" ]]; then
        RAW_MOTION_DIR="data/OmniCarryBox"
    else
        RAW_MOTION_DIR="data/${TASK_NAME}"
    fi
fi

# 网络架构、优化器与显存微批配置（PartyMimic 1024x3 WM + 0.625 梯形积分，双流 Actor 2048-1024-512-256 + Muon + EMA）
POLICY_ARCH="${POLICY_ARCH:-enc_dec}"
WM_HIDDEN="${WM_HIDDEN:-1024,1024,1024}"
POLICY_HIDDEN="${POLICY_HIDDEN:-2048,1024,512,256}"
ACTOR_LATENT_DIM="${ACTOR_LATENT_DIM:-32}"
OPTIMIZER="${OPTIMIZER:-muon}"
POLICY_EMA_DECAY="${POLICY_EMA_DECAY:-0.995}"
TERM_MODE="${TERM_MODE:-hybrid}"
IMAG_MICROBATCHES="${IMAG_MICROBATCHES:-1}"
HORIZON="${HORIZON:-32}"
SAVE_INTERVAL="${SAVE_INTERVAL:-500}"

# Stage 1 Refiner 参数（支持 REF_EXTRA_ARGS 追加任意 train.py 参数）
REF_ENVS="${REF_ENVS:-4096}"
REF_ITERS="${REF_ITERS:-1501}"
REF_LAST_ITER=$((REF_ITERS - 1))
PALM_SLIP_WEIGHT="${PALM_SLIP_WEIGHT:-0.35}"
REF_EXTRA_ARGS="${REF_EXTRA_ARGS:-}"
REF_EXTRA_ARR=()
if [[ -n "${REF_EXTRA_ARGS}" ]]; then
    read -r -a REF_EXTRA_ARR <<< "${REF_EXTRA_ARGS}"
fi

# Stage 2 & Stage 4 Rollout 采样参数
ROLLOUT_ENVS="${ROLLOUT_ENVS:-2048}"
MAX_REF_OBJ_ERR="${MAX_REF_OBJ_ERR:-0.08}"
ROLLOUT_DELAY_PROB="${ROLLOUT_DELAY_PROB:-0.55}"
ROLLOUT_DELAY2_PROB="${ROLLOUT_DELAY2_PROB:-0.30}"

# Stage 3 Tracker 参数（WM 热启动 + BC 快速退火归零 + 真机 20-40ms 动作延迟 + G1 机载相机 40-60ms/25Hz/盲区FK + 零滑移）
TRK_ENVS="${TRK_ENVS:-4096}"
TRK_ITERS="${TRK_ITERS:-1001}"
TRK_LAST_ITER=$((TRK_ITERS - 1))
BC_COEF="${BC_COEF:-1.0}"
BC_MIN_COEF="${BC_MIN_COEF:-0.0}"
BC_ANNEAL_ITERS="${BC_ANNEAL_ITERS:-$(( (TRK_ITERS * 65) / 100 ))}"
DELAY_WARMUP_ITERS="${DELAY_WARMUP_ITERS:-$(( (TRK_ITERS * 42) / 100 ))}"
ACTION_DELAY_PROB="${ACTION_DELAY_PROB:-0.50}"
ACTION_DELAY2_PROB="${ACTION_DELAY2_PROB:-0.35}"
CAM_DELAY2_PROB="${CAM_DELAY2_PROB:-0.50}"
CAM_DELAY3_PROB="${CAM_DELAY3_PROB:-0.35}"
CAM_ZOH_PERIOD="${CAM_ZOH_PERIOD:-2}"
CAM_OCCLUSION_PROB="${CAM_OCCLUSION_PROB:-0.25}"
TRK_RES_RATE_W="${TRK_RES_RATE_W:-0.15}"
TRK_RES_JERK_W="${TRK_RES_JERK_W:-0.10}"
STAND_STILL_RATIO="${STAND_STILL_RATIO:-0.12}"
STAND_STILL_WEIGHT="${STAND_STILL_WEIGHT:-0.48}"
FLAT_FEET_WEIGHT="${FLAT_FEET_WEIGHT:-12.0}"
CMD_NOISE_SCALE="${CMD_NOISE_SCALE:-2.0}"
TRK_EXTRA_ARGS="${TRK_EXTRA_ARGS:-}"
TRK_EXTRA_ARR=()
if [[ -n "${TRK_EXTRA_ARGS}" ]]; then
    read -r -a TRK_EXTRA_ARR <<< "${TRK_EXTRA_ARGS}"
fi

# Stage 4 & Stage 5 Generator 参数
SKIP_GENERATOR="${SKIP_GENERATOR:-0}"
GEN_FROM_SCRATCH="${GEN_FROM_SCRATCH:-0}"
DEFAULT_BASE_GEN="${REPO_DIR}/outputs/CarryBox_sm_v3_palmgrasp_lafan_full/ckpts/generator.ckpt"
BASE_GENERATOR_CKPT="${BASE_GENERATOR_CKPT:-${DEFAULT_BASE_GEN}}"
IL_WORKERS="${IL_WORKERS:-8}"
LAST_ACT_DROP="${LAST_ACT_DROP:-0.15}"
LAST_ACT_NOISE="${LAST_ACT_NOISE:-0.015}"
TERM_UP_STEPS="${TERM_UP_STEPS:-16}"
TERM_UP_FACTOR="${TERM_UP_FACTOR:-2}"
NORM_QUANTILE="${NORM_QUANTILE:-0.999}"

if [[ "${TASK_NAME}" == "CarryBox" || "${TASK_NAME}" == "PickBox" || "${TASK_NAME}" == "PushBox" ]]; then
    USE_TARGET="True"
else
    USE_TARGET="False"
fi

OUT_DIR="${REPO_DIR}/outputs/${TASK_NAME}_${EXP_NAME}"
CKPT_DIR="${OUT_DIR}/ckpts"
LOG_ROOT="${OUT_DIR}/logs"
REF_LOG="${LOG_ROOT}/refiner"
TRK_LOG="${LOG_ROOT}/tracker"
REF_ROOT="${OUT_DIR}/rollout_datasets/refiner"
REF_RAW="${REF_ROOT}/raw_npz"
REF_RL="${REF_ROOT}/rl_dataset"
TRK_ROOT="${OUT_DIR}/rollout_datasets/tracker_v4"
TRK_RAW="${TRK_ROOT}/raw_npz"

mkdir -p "${CKPT_DIR}" "${LOG_ROOT}" "${REF_LOG}" "${TRK_LOG}"

# -----------------------------------------------------------------------------
# 启动前必需资产校验
# -----------------------------------------------------------------------------
for req in \
    "${REPO_DIR}/descriptions/robots/g1/g1_29dof_rev_1_0_with_rubber_hand.urdf" \
    "${REPO_DIR}/${RAW_MOTION_DIR}"; do
    if [[ ! -e "${req}" ]]; then
        echo "[ERROR] 缺少必需资产路径: ${req}"
        exit 1
    fi
done

# 容忍 Isaac Sim / Omniverse C++ 进程退出析构假性返回码 (139 / 245)，仅当预期产物完整生成时放行
run_isaac_stage() {
    local expected_path="$1"
    shift
    set +e
    "$@"
    local rc=$?
    set -e
    if [[ ${rc} -ne 0 ]]; then
        if [[ ${rc} -eq 139 || ${rc} -eq 245 ]]; then
            if [[ -f "${expected_path}" ]] || { [[ -d "${expected_path}" ]] && find "${expected_path}" -name "*.npz" -print -quit | grep -q .; }; then
                echo "[WARN] Isaac Sim 退出析构返回码 ${rc}，但目标产物 '${expected_path}' 已完整生成，继续下一阶段..."
                return 0
            fi
        fi
        echo "[ERROR] 阶段执行失败 (exit=${rc}，未检测到预期产物 '${expected_path}')"
        exit ${rc}
    fi
}

echo "================================================================"
echo "[SuperMimic v3 Full Pipeline] GPUs=${CUDA_VISIBLE_DEVICES} (count=${NUM_VISIBLE_GPUS}, primary=${PRIMARY_GPU}, pipeline=${PIPELINE}, il_gpus=${IL_NUM_GPUS}) | python=$(which python)"
echo "  TASK / EXP        = ${TASK_NAME} / ${EXP_NAME}"
echo "  OUT_DIR           = ${OUT_DIR} (独立目录，不覆盖任何旧版权重)"
echo "  RAW_MOTION_DIR    = ${RAW_MOTION_DIR}"
echo "  ARCH              = ${POLICY_ARCH} (WM=${WM_HIDDEN}, Actor=${POLICY_HIDDEN}, Opt=${OPTIMIZER}, EMA=${POLICY_EMA_DECAY}, Term=${TERM_MODE})"
echo "  REFINER           = envs=${REF_ENVS}, iters=${REF_ITERS}"
echo "  TRACKER           = envs=${TRK_ENVS}, iters=${TRK_ITERS}, delay=(${ACTION_DELAY_PROB}, ${ACTION_DELAY2_PROB}), bc=${BC_COEF}->${BC_MIN_COEF}"
echo "  ROLLOUT_ENVS      = ${ROLLOUT_ENVS} | SKIP_GENERATOR=${SKIP_GENERATOR}"
echo "================================================================"

# =============================================================================
# Stage 0: 参考数据集离线物理可行性快速体检（非阻塞报告）
# =============================================================================
AUDIT_JSON="${OUT_DIR}/audit_raw_dataset.json"
if [[ "${SKIP_AUDIT:-0}" != "1" && ! -f "${AUDIT_JSON}" ]]; then
    echo ">>> [Stage 0/5] 运行参考数据集几何与单支撑联合 CoM 预审 -> ${AUDIT_JSON} ..."
    python -u scripts/sim2sim/audit_reference_dataset.py \
        --task "${TASK_NAME}" \
        --motion_folder "${RAW_MOTION_DIR}" \
        --kinematic_only \
        --out_json "${AUDIT_JSON}" 2>&1 | tee -a "${LOG_ROOT}/stage0_audit.log" || \
        echo "[WARN] Stage 0 离线预审非致命告警，继续主训练流程..."
fi

# =============================================================================
# Stage 1: 从头训练新一代论文全尺寸双流 Refiner
# =============================================================================
REFINER_OUT="${CKPT_DIR}/refiner.pt"
REF_EXPECTED="${REF_LOG}/model_${REF_LAST_ITER}.pt"

if [[ "${FORCE_RETRAIN_REFINER:-0}" == "1" ]]; then
    rm -f "${REFINER_OUT}" "${REF_EXPECTED}"
fi

if [[ -f "${REFINER_OUT}" ]]; then
    echo "[跳过 Stage 1/5] 已存在 ${REFINER_OUT} (如需重训请设 FORCE_RETRAIN_REFINER=1)"
else
    echo ">>> [Stage 1/5] 启动新一代 SuperMimic Refiner 训练 (iters=${REF_ITERS}) -> ${REF_LOG} ..."
    run_isaac_stage "${REF_EXPECTED}" \
        python -u scripts/supermimic/train.py \
        --task "Sugar-G129dof-${TASK_NAME}-Refiner" \
        --num_envs "${REF_ENVS}" \
        --horizon "${HORIZON}" \
        --motion_folder "${RAW_MOTION_DIR}" \
        --policy_arch "${POLICY_ARCH}" \
        --wm_hidden "${WM_HIDDEN}" \
        --policy_hidden "${POLICY_HIDDEN}" \
        --actor_latent_dim "${ACTOR_LATENT_DIM}" \
        --optimizer "${OPTIMIZER}" \
        --policy_ema_decay "${POLICY_EMA_DECAY}" \
        --term_mode "${TERM_MODE}" \
        --imag_microbatches "${IMAG_MICROBATCHES}" \
        --palm_slip_weight "${PALM_SLIP_WEIGHT}" \
        --max_iterations "${REF_ITERS}" \
        --save_interval "${SAVE_INTERVAL}" \
        --log_dir "${REF_LOG}" \
        --auto_resume \
        --headless \
        ${PIPELINE_ARGS[@]+"${PIPELINE_ARGS[@]}"} \
        ${REF_EXTRA_ARR[@]+"${REF_EXTRA_ARR[@]}"} 2>&1 | tee -a "${LOG_ROOT}/stage1_refiner.log"

    [[ -f "${REF_EXPECTED}" ]] || { echo "[ERROR] Stage 1 未找到 ${REF_EXPECTED}！"; exit 1; }
    cp -f "${REF_EXPECTED}" "${REFINER_OUT}"
    echo "[Stage 1/5 完成] 已归档 Refiner 权重 -> ${REFINER_OUT}"
fi

# =============================================================================
# Stage 2: Refiner Rollout 采样与落点过滤 -> 生成 rl_dataset
# =============================================================================
if [[ "${FORCE_REBUILD_RL:-0}" == "1" ]]; then
    rm -rf "${REF_ROOT}"
fi

if [[ -d "${REF_RL}" ]] && find "${REF_RL}" -name "robot_50hz.npz" -print -quit | grep -q .; then
    echo "[跳过 Stage 2/5] 已存在 ${REF_RL} (如需重采请设 FORCE_REBUILD_RL=1)"
else
    echo ">>> [Stage 2/5] 运行 Refiner Rollout 采样 (primary GPU=${PRIMARY_GPU}) -> ${REF_RAW} ..."
    mkdir -p "${REF_RAW}"
    run_isaac_stage "${REF_RAW}" \
        env CUDA_VISIBLE_DEVICES="${PRIMARY_GPU}" python -u scripts/supermimic/play.py \
        --task "Sugar-G129dof-${TASK_NAME}-Refiner-Rollout" \
        --num_envs "${ROLLOUT_ENVS}" \
        --checkpoint "${REFINER_OUT}" \
        --rollout_dir "${REF_RAW}" \
        --motion_folder "${RAW_MOTION_DIR}" \
        --headless 2>&1 | tee -a "${LOG_ROOT}/stage2_refiner_rollout.log"

    python -u scripts/sugar_rl/process_refiner_rollout.py \
        --data_dir "${REF_ROOT}" \
        --task_name "${TASK_NAME}" \
        --ref_dir "${RAW_MOTION_DIR}" \
        --max_final_obj_err "${MAX_REF_OBJ_ERR}" 2>&1 | tee -a "${LOG_ROOT}/stage2_refiner_process.log"

    RL_CNT=$(find "${REF_RL}" -name "robot_50hz.npz" | wc -l)
    if [[ "${RL_CNT}" -eq 0 ]]; then
        echo "[WARN] 阈值 ${MAX_REF_OBJ_ERR}m 下保留轨迹为 0，自动放宽至 0.15m 重新筛选..."
        python -u scripts/sugar_rl/process_refiner_rollout.py \
            --data_dir "${REF_ROOT}" \
            --task_name "${TASK_NAME}" \
            --ref_dir "${RAW_MOTION_DIR}" \
            --max_final_obj_err 0.15 2>&1 | tee -a "${LOG_ROOT}/stage2_refiner_process.log"
        RL_CNT=$(find "${REF_RL}" -name "robot_50hz.npz" | wc -l)
    fi
    echo "[Stage 2/5 完成] rl_dataset 有效轨迹数: ${RL_CNT}"
    [[ "${RL_CNT}" -gt 0 ]] || { echo "[ERROR] Stage 2 rl_dataset 为空，请检查 Stage 1 Refiner 质量！"; exit 1; }
fi

# =============================================================================
# Stage 3: 热启动继承 Stage 1 World Model，从头训练新一代全尺寸双流 Tracker
# =============================================================================
TRACKER_OUT="${CKPT_DIR}/tracker.pt"
TRK_EXPECTED="${TRK_LOG}/model_${TRK_LAST_ITER}.pt"

if [[ "${FORCE_RETRAIN_TRACKER:-0}" == "1" ]]; then
    rm -f "${TRACKER_OUT}" "${TRK_EXPECTED}"
fi

if [[ -f "${TRACKER_OUT}" ]]; then
    echo "[跳过 Stage 3/5] 已存在 ${TRACKER_OUT} (如需重训请设 FORCE_RETRAIN_TRACKER=1)"
else
    echo ">>> [Stage 3/5] 启动新一代 SuperMimic Tracker 训练 (热启动 Stage 1 WM, iters=${TRK_ITERS}) -> ${TRK_LOG} ..."
    run_isaac_stage "${TRK_EXPECTED}" \
        python -u scripts/supermimic/train.py \
        --task "Sugar-G129dof-${TASK_NAME}-Tracker" \
        --num_envs "${TRK_ENVS}" \
        --horizon "${HORIZON}" \
        --teacher_ckpt "${REFINER_OUT}" \
        --motion_folder "${REF_RL}" \
        --teacher_motion_folder "${RAW_MOTION_DIR}" \
        --policy_arch "${POLICY_ARCH}" \
        --wm_hidden "${WM_HIDDEN}" \
        --policy_hidden "${POLICY_HIDDEN}" \
        --actor_latent_dim "${ACTOR_LATENT_DIM}" \
        --optimizer "${OPTIMIZER}" \
        --policy_ema_decay "${POLICY_EMA_DECAY}" \
        --term_mode "${TERM_MODE}" \
        --imag_microbatches "${IMAG_MICROBATCHES}" \
        --bc_coef "${BC_COEF}" \
        --bc_min_coef "${BC_MIN_COEF}" \
        --bc_anneal_iters "${BC_ANNEAL_ITERS}" \
        --delay_warmup_iters "${DELAY_WARMUP_ITERS}" \
        --action_delay_prob "${ACTION_DELAY_PROB}" \
        --action_delay2_prob "${ACTION_DELAY2_PROB}" \
        --cam_delay2_prob "${CAM_DELAY2_PROB}" \
        --cam_delay3_prob "${CAM_DELAY3_PROB}" \
        --cam_zoh_period "${CAM_ZOH_PERIOD}" \
        --cam_occlusion_prob "${CAM_OCCLUSION_PROB}" \
        --palm_slip_weight "${PALM_SLIP_WEIGHT}" \
        --residual_rate_weight "${TRK_RES_RATE_W}" \
        --residual_jerk_weight "${TRK_RES_JERK_W}" \
        --stand_still_ratio "${STAND_STILL_RATIO}" \
        --stand_still_weight "${STAND_STILL_WEIGHT}" \
        --flat_feet_weight "${FLAT_FEET_WEIGHT}" \
        --cmd_noise_scale "${CMD_NOISE_SCALE}" \
        --max_iterations "${TRK_ITERS}" \
        --save_interval "${SAVE_INTERVAL}" \
        --log_dir "${TRK_LOG}" \
        --auto_resume \
        --headless \
        ${PIPELINE_ARGS[@]+"${PIPELINE_ARGS[@]}"} \
        ${TRK_EXTRA_ARR[@]+"${TRK_EXTRA_ARR[@]}"} 2>&1 | tee -a "${LOG_ROOT}/stage3_tracker.log"

    [[ -f "${TRK_EXPECTED}" ]] || { echo "[ERROR] Stage 3 未找到 ${TRK_EXPECTED}！"; exit 1; }
    cp -f "${TRK_EXPECTED}" "${TRACKER_OUT}"
    echo "[Stage 3/5 完成] 已归档 Tracker 权重 -> ${TRACKER_OUT}"
fi

if [[ "${SKIP_GENERATOR}" == "1" ]]; then
    echo "================================================================"
    echo "[DONE (SKIP_GENERATOR=1)] Stage 1 Refiner 与 Stage 3 Tracker 已全部完成！"
    echo "  Refiner : ${REFINER_OUT}"
    echo "  Tracker : ${TRACKER_OUT}"
    echo "================================================================"
    exit 0
fi

# =============================================================================
# Stage 4: Tracker Rollout 采样 + 终局物理门禁 + HER 打包 Zarr 数据集
# =============================================================================
HER_ZARR_NAME="il_dataset_her_54d_v4"
HER_DATASET_DIR="${TRK_ROOT}/${HER_ZARR_NAME}"
GEN_LOG_DIR="${LOG_ROOT}/generator_54d_v4"
GEN_NORM_PKL="${GEN_LOG_DIR}/normalizer.pkl"
GEN_OUT_CKPT="${CKPT_DIR}/generator_54d_v4.ckpt"
mkdir -p "${GEN_LOG_DIR}"

if [[ "${FORCE_REBUILD_IL:-0}" == "1" ]]; then
    rm -rf "${TRK_ROOT}" "${GEN_NORM_PKL}"
fi

if [[ -d "${TRK_RAW}" ]] && find "${TRK_RAW}" -name "*.npz" -print -quit | grep -q .; then
    echo "[跳过 Stage 4a/5] 已存在 ${TRK_RAW} (如需重采请设 FORCE_REBUILD_IL=1)"
else
    echo ">>> [Stage 4a/5] 运行 Tracker Rollout (${TRACKER_OUT}, primary GPU=${PRIMARY_GPU}) -> ${TRK_RAW} ..."
    mkdir -p "${TRK_RAW}"
    run_isaac_stage "${TRK_RAW}" \
        env CUDA_VISIBLE_DEVICES="${PRIMARY_GPU}" python -u scripts/supermimic/play.py \
        --task "Sugar-G129dof-${TASK_NAME}-Tracker-Rollout" \
        --checkpoint "${TRACKER_OUT}" \
        --num_envs "${ROLLOUT_ENVS}" \
        --rollout_dir "${TRK_RAW}" \
        --motion_folder "${REF_RL}" \
        --teacher_motion_folder "${RAW_MOTION_DIR}" \
        --teacher_ckpt "${REFINER_OUT}" \
        --action_delay_prob "${ROLLOUT_DELAY_PROB}" \
        --action_delay2_prob "${ROLLOUT_DELAY2_PROB}" \
        --headless 2>&1 | tee -a "${LOG_ROOT}/stage4_tracker_rollout.log"

    RAW_CNT=$(find "${TRK_RAW}" -name "*.npz" | wc -l)
    echo "[Stage 4a/5 完成] Tracker Rollout 轨迹数: ${RAW_CNT}"
    [[ "${RAW_CNT}" -gt 0 ]] || { echo "[ERROR] Stage 4a Tracker Rollout 为空！"; exit 1; }
fi

USE_WARM_GEN="0"
if [[ "${GEN_FROM_SCRATCH}" != "1" && -f "${BASE_GENERATOR_CKPT}" ]]; then
    USE_WARM_GEN="1"
fi

if [[ -f "${HER_DATASET_DIR}/.zgroup" ]]; then
    echo "[跳过 Stage 4b/5] 已存在 Zarr 数据集 ${HER_DATASET_DIR}"
else
    echo ">>> [Stage 4b/5] 打包终局物理门禁 + HER + 零速尾段 + 因果起步 -> ${HER_DATASET_DIR} ..."
    EXTRA_NORM_ARGS=()
    if [[ "${USE_WARM_GEN}" == "1" ]]; then
        EXTRA_NORM_ARGS=(--base_generator_ckpt "${BASE_GENERATOR_CKPT}" --export_union_normalizer "${GEN_NORM_PKL}")
    fi
    python -u scripts/sugar_rl/process_tracker_rollout.py \
        --data_dir "${TRK_ROOT}" \
        --out_zarr_name "${HER_ZARR_NAME}" \
        --rl_dataset_dir "${REF_RL}" \
        --hindsight_relabel \
        --zero_pad_vel \
        --prepend_stand_start \
        --normalizer_quantile "${NORM_QUANTILE}" \
        "${EXTRA_NORM_ARGS[@]}" 2>&1 | tee -a "${LOG_ROOT}/stage4_her_process.log"
fi

# =============================================================================
# Stage 5: 训练配套 54D+EMA Diffusion Command Generator (sugar_il)
# =============================================================================
if [[ "${USE_WARM_GEN}" == "1" ]]; then
    IL_EPOCHS="${IL_EPOCHS:-81}"
    GEN_LR="${GEN_LR:-1e-4}"
    LR_WARMUP="${LR_WARMUP:-200}"
    START_CKPT_ARG="policy.start_ckpt_path=${BASE_GENERATOR_CKPT}"
else
    IL_EPOCHS="${IL_EPOCHS:-601}"
    GEN_LR="${GEN_LR:-1e-4}"
    LR_WARMUP="${LR_WARMUP:-500}"
    START_CKPT_ARG="policy.start_ckpt_path=null"
fi
LAST_EPOCH=$((IL_EPOCHS - 1))

if [[ -f "${GEN_OUT_CKPT}" && "${FORCE_RETRAIN_GEN:-0}" != "1" ]]; then
    echo "[跳过 Stage 5/5] 已存在 ${GEN_OUT_CKPT} (如需重训请设 FORCE_RETRAIN_GEN=1)"
else
    if [[ -f "${GEN_LOG_DIR}/checkpoints/latest.ckpt" ]]; then
        RESUME_FLAG="True"
        echo ">>> [Stage 5/5] 检测到已有断点 latest.ckpt，续训 54D+EMA Generator 至 ${IL_EPOCHS} 轮 ..."
    else
        RESUME_FLAG="False"
        echo ">>> [Stage 5/5] 启动 54D+EMA Generator 训练 (warm_start=${USE_WARM_GEN}, epochs=${IL_EPOCHS}) ..."
    fi

    if [[ "${IL_NUM_GPUS}" -ge 2 ]] && command -v accelerate >/dev/null 2>&1; then
        IL_MASTER_PORT="${IL_MASTER_PORT:-$((29500 + (${PRIMARY_GPU:-0} * 37) + (RANDOM % 200)))}"
        IL_LAUNCH_CMD=(accelerate launch --multi_gpu --num_processes "${IL_NUM_GPUS}" --main_process_port "${IL_MASTER_PORT}")
        echo ">>> [Stage 5/5] 使用 ${IL_NUM_GPUS} 张 GPU (DDP port=${IL_MASTER_PORT}) 并行训练 Generator ..."
    else
        IL_LAUNCH_CMD=(python -u)
    fi

    "${IL_LAUNCH_CMD[@]}" scripts/sugar_il/train.py \
        --config-name train_generator_workspace.yaml \
        "task=${TASK_NAME}" \
        "use_target=${USE_TARGET}" \
        "supports_stand_start=True" \
        "use_proprio=False" \
        "training.use_ema=True" \
        "policy.last_action_drop_prob=${LAST_ACT_DROP}" \
        "policy.last_action_noise_std=${LAST_ACT_NOISE}" \
        "terminal_upsample_steps=${TERM_UP_STEPS}" \
        "terminal_upsample_factor=${TERM_UP_FACTOR}" \
        "num_epochs=${IL_EPOCHS}" \
        "optimizer.lr=${GEN_LR}" \
        "training.lr_warmup_steps=${LR_WARMUP}" \
        "training.resume=${RESUME_FLAG}" \
        "${START_CKPT_ARG}" \
        "checkpoint.save_last_ckpt=True" \
        "dataloader.num_workers=${IL_WORKERS}" \
        "val_dataloader.num_workers=${IL_WORKERS}" \
        "log_path=${GEN_LOG_DIR}" \
        "dataset_path=${HER_DATASET_DIR}" 2>&1 | tee -a "${LOG_ROOT}/stage5_generator.log"

    LATEST_EPOCH_CKPT="${GEN_LOG_DIR}/epoch_checkpoints/epoch=${LAST_EPOCH}.ckpt"
    if [[ ! -f "${LATEST_EPOCH_CKPT}" ]]; then
        LATEST_EPOCH_CKPT="$(ls -t "${GEN_LOG_DIR}"/epoch_checkpoints/epoch=*.ckpt 2>/dev/null | head -n 1 || true)"
    fi
    [[ -f "${LATEST_EPOCH_CKPT}" ]] || { echo "[ERROR] Stage 5 未找到 Generator epoch checkpoint！"; exit 1; }
    cp -f "${LATEST_EPOCH_CKPT}" "${GEN_OUT_CKPT}"
fi

echo "================================================================"
echo "[ALL 5 STAGES COMPLETE] 全套新一代权重已归档至: ${CKPT_DIR}"
echo "  1. Refiner   : ${REFINER_OUT}"
echo "  2. Tracker   : ${TRACKER_OUT}"
echo "  3. Generator : ${GEN_OUT_CKPT}"
echo "================================================================"

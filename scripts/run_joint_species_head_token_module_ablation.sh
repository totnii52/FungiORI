#!/usr/bin/env bash
set -euo pipefail

GPU=${GPU:-0}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

TRAIN_SCRIPT=${TRAIN_SCRIPT:-src/train_dnabert2_joint_species_aware.py}

MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:-zhihan1996/DNABERT-2-117M}
DATA_ROOT=${DATA_ROOT:-data/internal_benchmark_near_only}
NEG_STRATEGY=${NEG_STRATEGY:-near_only}

OUT_ROOT=${OUT_ROOT:-outputs_joint_species_head_token_module_ablation}

SEEDS=${SEEDS:-"42"}

MAX_LENGTH=${MAX_LENGTH:-320}
EPOCHS=${EPOCHS:-8}
PATIENCE=${PATIENCE:-3}

BATCH_SIZE=${BATCH_SIZE:-1}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-2}
GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-4}

LR=${LR:-2e-5}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.01}
DROPOUT=${DROPOUT:-0.1}
HEAD_HIDDEN_DIM=${HEAD_HIDDEN_DIM:-256}
SPECIES_EMB_DIM=${SPECIES_EMB_DIM:-32}

POOLING=${POOLING:-attention}
HEAD_TYPE=${HEAD_TYPE:-species_head}

FP16_FLAG=${FP16_FLAG:-"--fp16"}
GRAD_CKPT_FLAG=${GRAD_CKPT_FLAG:-"--gradient_checkpointing"}

SKIP_EXISTING=${SKIP_EXISTING:-1}

mkdir -p "${OUT_ROOT}"

if [[ ! -f "${TRAIN_SCRIPT}" ]]; then
    echo "[ERROR] Training script not found: ${TRAIN_SCRIPT}"
    exit 1
fi

run_one () {
    local token_module=$1
    local seed=$2

    local cfg="joint_species_head_${token_module}"
    local out_dir="${OUT_ROOT}/${cfg}/seed_${seed}"

    if [[ "${SKIP_EXISTING}" == "1" && -f "${out_dir}/final_metrics.json" ]]; then
        echo
        echo "[SKIP] Existing result found:"
        echo "       ${out_dir}/final_metrics.json"
        return 0
    fi

    echo
    echo "======================================================"
    echo "[RUN] cfg=${cfg}"
    echo "[RUN] token_module=${token_module}"
    echo "[RUN] pooling=${POOLING}"
    echo "[RUN] head_type=${HEAD_TYPE}"
    echo "[RUN] seed=${seed}"
    echo "[RUN] out_dir=${out_dir}"
    echo "======================================================"

    CUDA_VISIBLE_DEVICES="${GPU}" python "${TRAIN_SCRIPT}" \
        --model_name_or_path "${MODEL_NAME_OR_PATH}" \
        --data_root "${DATA_ROOT}" \
        --neg_strategy "${NEG_STRATEGY}" \
        --output_dir "${out_dir}" \
        --cfg "${cfg}" \
        --token_module "${token_module}" \
        --pooling "${POOLING}" \
        --head_type "${HEAD_TYPE}" \
        --seed "${seed}" \
        --max_length "${MAX_LENGTH}" \
        --epochs "${EPOCHS}" \
        --patience "${PATIENCE}" \
        --batch_size "${BATCH_SIZE}" \
        --eval_batch_size "${EVAL_BATCH_SIZE}" \
        --lr "${LR}" \
        --weight_decay "${WEIGHT_DECAY}" \
        --dropout "${DROPOUT}" \
        --head_hidden_dim "${HEAD_HIDDEN_DIM}" \
        --species_emb_dim "${SPECIES_EMB_DIM}" \
        --grad_accum_steps "${GRAD_ACCUM_STEPS}" \
        ${FP16_FLAG} \
        ${GRAD_CKPT_FLAG}
}

for seed in ${SEEDS}; do
    run_one "none"           "${seed}"
    run_one "lightconv"      "${seed}"
    run_one "multiscale_cnn" "${seed}"
    run_one "dilated_tcn"    "${seed}"
    run_one "rc_lightconv"   "${seed}"
done

echo
echo "[OK] Joint species-head token-module ablation finished."
echo "[OK] Outputs written to: ${OUT_ROOT}"

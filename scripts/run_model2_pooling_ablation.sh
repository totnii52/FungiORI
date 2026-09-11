#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

export TOKENIZERS_PARALLELISM=false

GPU="${GPU:-0}"

MODEL_PATH="${MODEL_PATH:-zhihan1996/DNABERT-2-117M}"
DATA_ROOT="${DATA_ROOT:-data/internal_benchmark_near_only}"
NEG_STRATEGY="${NEG_STRATEGY:-near_only}"

OUT_ROOT="${OUT_ROOT:-outputs_model2_pooling_ablation}"

EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-2}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-4}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-8}"
NUM_WORKERS="${NUM_WORKERS:-2}"

# 先用 3 个 seed 快速判断；最终建议改成 2026 2027 2028 2029 2030
SEEDS="${SEEDS:-2026 2027 2028}"

# 是否额外跑 single pooling + LoRA。
# 默认不跑，避免计算量过大。
RUN_SINGLE_LORA="${RUN_SINGLE_LORA:-0}"

declare -A BEST_L
BEST_L["GR00070001"]=1000
BEST_L["GR00070002"]=1000
BEST_L["GR00070003"]=200
BEST_L["GR00070004"]=800
BEST_L["GR00070005"]=400

SPECIES_LIST=(
  "GR00070001"
  "GR00070002"
  "GR00070003"
  "GR00070004"
  "GR00070005"
)

calc_max_len () {
  local L="$1"
  local M=$(( L / 4 + 64 ))
  if [[ "${M}" -lt 128 ]]; then
    M=128
  fi
  if [[ "${M}" -gt 1024 ]]; then
    M=1024
  fi
  echo "${M}"
}

run_one () {
  local CFG="$1"
  local POOLING="$2"
  local USE_LORA="$3"
  local LR="$4"
  local LORA_TARGETS="$5"
  local LORA_R="$6"
  local LORA_ALPHA="$7"
  local LORA_DROPOUT="$8"

  echo
  echo "============================================================"
  echo "[CFG] ${CFG}"
  echo "[POOLING] ${POOLING}"
  echo "[USE_LORA] ${USE_LORA}"
  echo "[LR] ${LR}"
  echo "============================================================"

  for SPECIES in "${SPECIES_LIST[@]}"; do
    LENGTH="${BEST_L[$SPECIES]}"
    MAX_LENGTH="$(calc_max_len "${LENGTH}")"

    for SEED in ${SEEDS}; do
      DATA_DIR="${DATA_ROOT}/${NEG_STRATEGY}/${SPECIES}/L${LENGTH}/seed${SEED}"
      OUT_DIR="${OUT_ROOT}/${CFG}/${NEG_STRATEGY}/${SPECIES}/L${LENGTH}/seed${SEED}"

      echo
      echo "------------------------------------------------------------"
      echo "[RUN] cfg=${CFG} species=${SPECIES} L=${LENGTH} seed=${SEED}"
      echo "[DATA] ${DATA_DIR}"
      echo "[OUT ] ${OUT_DIR}"
      echo "[MAX_LENGTH] ${MAX_LENGTH}"
      echo "------------------------------------------------------------"

      if [[ ! -d "${DATA_DIR}" ]]; then
        echo "[SKIP] DATA_DIR not found: ${DATA_DIR}"
        continue
      fi

      if [[ -f "${OUT_DIR}/final_metrics.json" ]]; then
        echo "[SKIP] Existing final_metrics.json: ${OUT_DIR}/final_metrics.json"
        continue
      fi

      mkdir -p "${OUT_DIR}"

      CMD=(
        python src/train_model2_dnabert2_pooling_full_eval.py
        --model_path "${MODEL_PATH}"
        --data_dir "${DATA_DIR}"
        --output_dir "${OUT_DIR}"
        --species "${SPECIES}"
        --length "${LENGTH}"
        --seed "${SEED}"
        --neg_strategy "${NEG_STRATEGY}"
        --pooling "${POOLING}"
        --max_length "${MAX_LENGTH}"
        --epochs "${EPOCHS}"
        --batch_size "${BATCH_SIZE}"
        --eval_batch_size "${EVAL_BATCH_SIZE}"
        --grad_accum_steps "${GRAD_ACCUM_STEPS}"
        --lr "${LR}"
        --num_workers "${NUM_WORKERS}"
        --fp16
      )

      if [[ "${USE_LORA}" == "1" ]]; then
        CMD+=(
          --use_lora
          --lora_targets "${LORA_TARGETS}"
          --lora_r "${LORA_R}"
          --lora_alpha "${LORA_ALPHA}"
          --lora_dropout "${LORA_DROPOUT}"
        )
      fi

      CUDA_VISIBLE_DEVICES="${GPU}" "${CMD[@]}" 2>&1 | tee "${OUT_DIR}/train.log"
    done
  done
}

echo
echo "============================================================"
echo "[INFO] Model 2 pooling ablation"
echo "============================================================"
echo "[INFO] GPU             : ${GPU}"
echo "[INFO] MODEL_PATH      : ${MODEL_PATH}"
echo "[INFO] DATA_ROOT       : ${DATA_ROOT}"
echo "[INFO] OUT_ROOT        : ${OUT_ROOT}"
echo "[INFO] NEG_STRATEGY    : ${NEG_STRATEGY}"
echo "[INFO] SEEDS           : ${SEEDS}"
echo "[INFO] RUN_SINGLE_LORA : ${RUN_SINGLE_LORA}"
echo

# ------------------------------------------------------------
# A. Single pooling ablation, no LoRA.
# mean pooling 已经是 Model 0，不重跑。
# ------------------------------------------------------------

run_one "max_fullft"       "max"       "0" "2e-5" "none" 0 0 0
run_one "first_fullft"     "first"     "0" "2e-5" "none" 0 0 0
run_one "attention_fullft" "attention" "0" "2e-5" "none" 0 0 0

# ------------------------------------------------------------
# B. MultiPool without LoRA.
# 这个用于判断 MultiPool 本身是否比 mean pooling 更好。
# ------------------------------------------------------------

run_one "multipool_fullft" "multipool" "0" "2e-5" "none" 0 0 0

# ------------------------------------------------------------
# C. True Model 2: DNABERT2 + LoRA + MultiPool.
# 用你前面诊断里更合理的 Wqkv + lr=1e-4 + r16。
# ------------------------------------------------------------

run_one "multipool_lora_Wqkv_lr1e-4_r16_a32_d005" \
        "multipool" \
        "1" \
        "1e-4" \
        "Wqkv" \
        "16" \
        "32" \
        "0.05"

# ------------------------------------------------------------
# D. Optional: single pooling + LoRA.
# 只有当你想严格比较“同一 LoRA 条件下 pooling 差异”时再跑。
# ------------------------------------------------------------

if [[ "${RUN_SINGLE_LORA}" == "1" ]]; then
  run_one "max_lora_Wqkv_lr1e-4_r16_a32_d005" \
          "max" "1" "1e-4" "Wqkv" "16" "32" "0.05"

  run_one "first_lora_Wqkv_lr1e-4_r16_a32_d005" \
          "first" "1" "1e-4" "Wqkv" "16" "32" "0.05"

  run_one "attention_lora_Wqkv_lr1e-4_r16_a32_d005" \
          "attention" "1" "1e-4" "Wqkv" "16" "32" "0.05"
fi

echo
echo "[OK] Finished Model 2 pooling ablation."
echo "[OK] Outputs under: ${OUT_ROOT}"

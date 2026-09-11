#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ORI_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
ENV_NAME="${CONDA_ENV_NAME:-ori_dnabert2_clean}"
GPU_INDEX="${GPU_INDEX:-0}"
CHECKPOINT="${SPOMBE_BASE_CHECKPOINT:-$ROOT/outputs_final_rc_gatedfusion_checkpoint/seed_42/best_model.pt}"
DATA_ROOT="${SPOMBE_DATA_ROOT:-$ROOT/spombe_generalization_revision/02_gc_chromosome_split}"
EXTERNAL_ROOT="${SPOMBE_EXTERNAL_ROOT:-$ROOT/spombe_generalization_revision/03_external_candidates/expanded_set}"
RESULT_ROOT="${SPOMBE_RESULT_ROOT:-$ROOT/spombe_generalization_revision/04_branch_training_results}"

mkdir -p "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export PYTHONUNBUFFERED=1

for length in 800 1600 2000 2400; do
  out="$RESULT_ROOT/L${length}"
  mkdir -p "$out"
  conda run -n "$ENV_NAME" --no-capture-output python \
    "$ROOT/scripts/train_spombe_branch_long_window.py" \
    --project-root "$ROOT" \
    --checkpoint "$CHECKPOINT" \
    --data-dir "$DATA_ROOT/L${length}" \
    --external-csv "$EXTERNAL_ROOT/L${length}/external_validation.csv" \
    --output-dir "$out" \
    --max-length 512 \
    --epochs 20 \
    --patience 5 \
    --batch-size 2 \
    --grad-accum 8 \
    --lr 1e-4 \
    --seed 2026 \
    --fp16 2>&1 | tee "$out/run.log"
done

conda run -n "$ENV_NAME" --no-capture-output python \
  "$ROOT/scripts/plot_spombe_long_window_results.py" \
  --results-root "$RESULT_ROOT" \
  --out-dir "$RESULT_ROOT/summary"

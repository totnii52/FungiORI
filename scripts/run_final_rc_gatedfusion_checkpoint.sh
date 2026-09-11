#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${1:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
GPU="${GPU:-0}"
OUT_DIR="${OUT_DIR:-outputs_final_rc_gatedfusion_checkpoint/seed_42}"

cd "${ROOT}"

TRAIN_SCRIPT="src/train_dnabert2_gatedfusion_joint_species.py"
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-zhihan1996/DNABERT-2-117M}"
DATA_ROOT="${DATA_ROOT:-data/internal_benchmark_near_only}"

if [[ ! -f "${TRAIN_SCRIPT}" ]]; then
    echo "[ERROR] Missing training script: ${TRAIN_SCRIPT}" >&2
    exit 1
fi

if [[ ! -d "${DATA_ROOT}" ]]; then
    echo "[ERROR] Missing data root: ${DATA_ROOT}" >&2
    exit 1
fi

if ! grep -q 'output_dir / "best_model.pt"' "${TRAIN_SCRIPT}"; then
    echo "[ERROR] Checkpoint-saving patch is not installed." >&2
    echo "Run: python patch_save_rc_gatedfusion_checkpoint.py" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"

export CUDA_VISIBLE_DEVICES="${GPU}"
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "============================================================"
echo "FINAL RC-LIGHTCONV + GATEDFUSION RETRAIN"
echo "============================================================"
echo "ROOT       : ${ROOT}"
echo "GPU        : ${GPU}"
echo "OUT_DIR    : ${OUT_DIR}"
echo "MODEL      : ${MODEL_NAME_OR_PATH}"
echo "DATA_ROOT  : ${DATA_ROOT}"
echo

python "${TRAIN_SCRIPT}" \
    --model_name_or_path "${MODEL_NAME_OR_PATH}" \
    --data_root "${DATA_ROOT}" \
    --neg_strategy near_only \
    --output_dir "${OUT_DIR}" \
    --cfg joint_species_head_gatedfusion_rc_lightconv \
    --local_module rc_lightconv \
    --pooling attention \
    --head_type species_head \
    --seed 42 \
    --max_length 320 \
    --epochs 8 \
    --patience 3 \
    --batch_size 1 \
    --eval_batch_size 2 \
    --lr 2e-5 \
    --weight_decay 0.01 \
    --warmup_ratio 0.06 \
    --dropout 0.1 \
    --head_hidden_dim 256 \
    --species_emb_dim 32 \
    --gate_hidden_dim 256 \
    --gate_type vector \
    --grad_accum_steps 4 \
    --num_workers 0 \
    --fp16 \
    --gradient_checkpointing

echo
echo "============================================================"
echo "OUTPUT CHECK"
echo "============================================================"

ls -lh "${OUT_DIR}"

if [[ ! -f "${OUT_DIR}/best_model.pt" ]]; then
    echo "[ERROR] Training finished but best_model.pt was not created." >&2
    exit 1
fi

python - "${OUT_DIR}" <<'PY'
import json
import sys
from pathlib import Path

import pandas as pd
import torch

out_dir = Path(sys.argv[1])
checkpoint_path = out_dir / "best_model.pt"

try:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
except TypeError:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

print("\n===== CHECKPOINT =====")
print("path:", checkpoint_path)
print("top-level keys:", list(checkpoint.keys()))
print("state tensors:", len(checkpoint["model_state_dict"]))
print("best_epoch:", checkpoint.get("best_epoch"))
print("best_score:", checkpoint.get("best_score"))
print("best_threshold:", checkpoint.get("best_threshold"))
print("architecture:")
print(json.dumps(checkpoint.get("architecture", {}), indent=2))

metrics_path = out_dir / "final_metrics_flat.csv"
if metrics_path.exists():
    metrics = pd.read_csv(metrics_path)
    columns = [
        column
        for column in [
            "cfg",
            "best_epoch",
            "best_threshold",
            "val_auc",
            "val_mcc",
            "test_auc",
            "test_auprc",
            "test_mcc",
            "test_f1",
            "test_acc",
            "test_precision",
            "test_recall",
            "test_specificity",
        ]
        if column in metrics.columns
    ]
    print("\n===== METRICS =====")
    print(metrics[columns].to_string(index=False))
PY

echo
echo "[OK] Final checkpoint:"
echo "${ROOT}/${OUT_DIR}/best_model.pt"

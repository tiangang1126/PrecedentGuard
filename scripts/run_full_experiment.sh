#!/usr/bin/env bash
# One-shot driver — runs Week 1 → Week 6 sequentially.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PGSEC_GPU_INDEX="${PGSEC_GPU_INDEX:-5}"
export PGSEC_GPU_BINDING="${PGSEC_GPU_BINDING:-GPU-a58b5dff-77f7-2dca-ba31-324415b10592}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${PGSEC_GPU_BINDING}}"
export PGSEC_CUDA_VISIBLE_DEVICES="${PGSEC_CUDA_VISIBLE_DEVICES:-${PGSEC_GPU_INDEX}}"

python scripts/prepare_agentharm_data.py \
    --output "${AGENTHARM_PATH:-data_norm/agentharm_full_normalized.jsonl}" \
    --legacy-output data_raw/agentharm/agentharm.jsonl

bash scripts/week1_main_matrix.sh
bash scripts/week2_ood_fpr.sh
bash scripts/week3_ablation.sh
bash scripts/week4_poison_latency.sh
bash scripts/week5_annotation_rewrite.sh
bash scripts/week6_release.sh

echo "[ALL DONE] 6-week experiment matrix complete."

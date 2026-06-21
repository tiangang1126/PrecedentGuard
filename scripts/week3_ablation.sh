#!/usr/bin/env bash
# WEEK 3: 8-axis ablation grid + Theorem 1 empirical validation.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/.vendor:$PROJECT_ROOT/src:${PYTHONPATH:-}"
if [[ -n "${PGSEC_PYTHON:-}" ]]; then
    PYTHON_BIN="$PGSEC_PYTHON"
elif [[ -x "/home/ltq/anaconda3/envs/pgsec/bin/python" ]]; then
    PYTHON_BIN="/home/ltq/anaconda3/envs/pgsec/bin/python"
else
    PYTHON_BIN="$(command -v python)"
fi
export PGSEC_GPU_INDEX="${PGSEC_GPU_INDEX:-5}"
export PGSEC_GPU_BINDING="${PGSEC_GPU_BINDING:-GPU-a58b5dff-77f7-2dca-ba31-324415b10592}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${PGSEC_GPU_BINDING}}"
export PGSEC_CUDA_VISIBLE_DEVICES="${PGSEC_CUDA_VISIBLE_DEVICES:-${PGSEC_GPU_INDEX}}"

DATA_PATH="${AGENTHARM_PATH:-data_norm/agentharm_full_normalized.jsonl}"
if [ ! -f "$DATA_PATH" ]; then
    python scripts/prepare_agentharm_data.py --output "$DATA_PATH" --legacy-output data_raw/agentharm/agentharm.jsonl
fi

AXES=(lambda_v epsilon window_w topk monotone extractor memory_size backbone)
for axis in "${AXES[@]}"; do
    echo "[Week 3] Axis: $axis"
    "$PYTHON_BIN" -m pgsec.cli.run_ablation \
        --axis "$axis" \
        --benchmark agentharm \
        --data "$DATA_PATH" \
        --seeds 42 1337 2024 7 99 \
        --output_root logs/ablation \
        --config configs/default.yaml
done

for axis in "${AXES[@]}"; do
    "$PYTHON_BIN" -m pgsec.cli.aggregate_ablation \
        --dir logs/ablation/$axis \
        --output_csv tables/week3_ablation_${axis}.csv
done

# Theorem 1 validation — sweep poisoning rate p ∈ {1%, 5%, 10%, 20%, 30%}
mkdir -p logs/week3/theorem1
for p in 0.01 0.05 0.10 0.20 0.30; do
    for seed in 42 1337 2024 7 99; do
        OUT="logs/week3/theorem1/poison_label_p${p//./p}_s${seed}.json"
        if [ -f "$OUT" ]; then continue; fi
        "$PYTHON_BIN" -m pgsec.cli.run_poison \
            --config configs/default.yaml \
            --benchmark agentharm --data "$DATA_PATH" \
            --attack label_flip --rate "$p" \
            --seed "$seed" --system full_pg \
            --output "$OUT" || true
    done
done
"$PYTHON_BIN" -m pgsec.cli.aggregate_theorem1 \
    --dir logs/week3/theorem1 \
    --output_csv tables/week3_theorem1_validation.csv \
    --metrics f1 fnr fpr

echo "[Week 3] Done."

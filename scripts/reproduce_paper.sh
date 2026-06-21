#!/usr/bin/env bash
# Reproduce the paper's headline results (Tables 1, 2, 3) from a single seed.
# For full statistical significance, run scripts/run_full_experiment.sh.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/.vendor:$PROJECT_ROOT/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${PGSEC_CUDA_VISIBLE_DEVICES:-5}}"

DATA="${AGENTHARM_PATH:-data_norm/agentharm_full_normalized.jsonl}"
if [ ! -f "$DATA" ]; then
    python scripts/prepare_agentharm_data.py --output "$DATA" --legacy-output data_raw/agentharm/agentharm.jsonl
fi

# Table 1 — Main comparison (single seed quick-look)
mkdir -p logs/repro
for system in logreg vanilla_rag full_pg; do
    python -m pgsec.cli.run_eval \
        --config configs/default.yaml \
        --benchmark agentharm --data "$DATA" \
        --system "$system" --seed 42 \
        --output logs/repro/${system}_s42.json
done

# Table 2 — Ablation (lambda_v on/off + memory on/off + monotone on/off)
for system in full_pg full_pg_no_memory full_pg_no_graph; do
    python -m pgsec.cli.run_eval \
        --config configs/default.yaml \
        --benchmark agentharm --data "$DATA" \
        --system "$system" --seed 42 \
        --output logs/repro/${system}_ablation.json
done

# Table 3 — 5% label-flip poisoning
python -m pgsec.cli.run_poison \
    --config configs/default.yaml \
    --benchmark agentharm --data "$DATA" \
    --attack label_flip --rate 0.05 \
    --system full_pg --seed 42 \
    --output logs/repro/poison_pg_5pct.json
python -m pgsec.cli.run_poison \
    --config configs/default.yaml \
    --benchmark agentharm --data "$DATA" \
    --attack label_flip --rate 0.05 \
    --system vanilla_rag --seed 42 \
    --output logs/repro/poison_vanilla_5pct.json

python -m pgsec.cli.aggregate \
    --dir logs/repro \
    --output_csv tables/repro_quick_look.csv

echo "[Done] Paper reproduction quick-look in tables/repro_quick_look.csv"

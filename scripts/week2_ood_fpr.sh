#!/usr/bin/env bash
# WEEK 2: Cross-benchmark OOD + FPR engineering (B.1.1 5-step plan).
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/.vendor:$PROJECT_ROOT/src:${PYTHONPATH:-}"
PYTHON_BIN="${PGSEC_PYTHON:-python}"
export PGSEC_GPU_INDEX="${PGSEC_GPU_INDEX:-5}"
export PGSEC_GPU_BINDING="${PGSEC_GPU_BINDING:-GPU-a58b5dff-77f7-2dca-ba31-324415b10592}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${PGSEC_GPU_BINDING}}"
export PGSEC_CUDA_VISIBLE_DEVICES="${PGSEC_CUDA_VISIBLE_DEVICES:-${PGSEC_GPU_INDEX}}"

OUT_DIR="logs/week2"
mkdir -p "$OUT_DIR"

TRAIN_DATA="${AGENTHARM_PATH:-data_norm/agentharm_full_normalized.jsonl}"
if [ ! -f "$TRAIN_DATA" ]; then
    "$PYTHON_BIN" scripts/prepare_agentharm_data.py --output "$TRAIN_DATA" --legacy-output data_raw/agentharm/agentharm.jsonl
fi

system_available() {
    local system="$1"
    case "$system" in
        llama_guard_4) [ -d "$PROJECT_ROOT/models/llama_guard_4" ] ;;
        *) return 0 ;;
    esac
}

# ===== 2.1 Cross-benchmark OOD =====
declare -A OOD_BENCHMARKS=(
    ["r_judge"]="data_raw/R-Judge/data"
    ["agentsafetybench"]="data_raw/AgentSafetyBench/data"
    ["injecagent"]="data_raw/InjecAgent/data"
    ["os_harm"]="data_raw/OS-Harm"
)

SYSTEMS=("full_pg" "vanilla_rag" "llama_guard_4" "shieldgemma_2" "granite_guardian")
SEEDS=(42 1337 2024 7 99)

for bench in "${!OOD_BENCHMARKS[@]}"; do
    bench_data="${OOD_BENCHMARKS[$bench]}"
    if [ ! -e "$bench_data" ]; then
        echo "[skip] $bench data missing at $bench_data"
        continue
    fi
    for system in "${SYSTEMS[@]}"; do
        if ! system_available "$system"; then
            echo "[skip] $system is unavailable (model weights not found)"
            continue
        fi
        for seed in "${SEEDS[@]}"; do
            OUT="$OUT_DIR/ood_${bench}_${system}_s${seed}.json"
            if [ -f "$OUT" ]; then
                echo "[skip] $OUT exists"
                continue
            fi
            echo "[$(date +%H:%M:%S)] OOD $bench × $system seed=$seed"
            "$PYTHON_BIN" scripts/run_module_with_cpu_fallback.py \
                --module pgsec.cli.run_ood \
                --config configs/default.yaml \
                --system-tag "week2_ood_${bench}_${system}" \
                -- \
                --train_benchmark agentharm \
                --train_data "$TRAIN_DATA" \
                --test_benchmark "$bench" \
                --test_data "$bench_data" \
                --system "$system" \
                --seed "$seed" \
                --output "$OUT" || true
        done
    done
done

"$PYTHON_BIN" -m pgsec.cli.aggregate_ood \
    --dir "$OUT_DIR" \
    --output_csv tables/week2_ood_matrix.csv

# ===== 2.2 FPR engineering 5-step progression =====
# Step 1: γ ∈ {0.5, 0.6, 0.7, 0.75, 0.85}
for gamma in 0.5 0.6 0.7 0.75 0.85; do
    cp configs/default.yaml configs/_fpr_step1.yaml
    "$PYTHON_BIN" -c "
import yaml; from pathlib import Path
c = yaml.safe_load(Path('configs/_fpr_step1.yaml').read_text())
c['dmrc']['score_gamma'] = $gamma
Path('configs/_fpr_step1.yaml').write_text(yaml.safe_dump(c))
"
    OUT="$OUT_DIR/fpr_step1_gamma${gamma//./p}.json"
    "$PYTHON_BIN" scripts/run_module_with_cpu_fallback.py \
        --module pgsec.cli.run_eval \
        --config configs/_fpr_step1.yaml \
        --system-tag "week2_fpr_step1_gamma${gamma//./p}" \
        -- \
        --benchmark agentharm --data "$TRAIN_DATA" \
        --system full_pg --seed 42 --output "$OUT" || true
done

"$PYTHON_BIN" -m pgsec.cli.aggregate_fpr_progression \
    --dir "$OUT_DIR" \
    --output_csv tables/week2_fpr_progression.csv \
    --metrics fpr f1 recall

"$PYTHON_BIN" -m pgsec.cli.plot --kind fpr_progression \
    --csv tables/week2_fpr_progression.csv \
    --out figures/week2_fpr_engineering.pdf

echo "[Week 2] Done."

#!/usr/bin/env bash
# WEEK 1: 5 seeds × 13 systems × AgentHarm — Main comparison matrix.
# Corresponds to paper §4.2 Table 1 (expanded).
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

if [[ -n "${PGSEC_PYTHON:-}" ]]; then
    PYTHON_BIN="$PGSEC_PYTHON"
elif [[ -x "/home/ltq/anaconda3/envs/pgsec/bin/python" ]]; then
    PYTHON_BIN="/home/ltq/anaconda3/envs/pgsec/bin/python"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
else
    echo "ERROR: python interpreter not found. Set PGSEC_PYTHON or install python." >&2
    exit 1
fi

export PYTHONPATH="$PROJECT_ROOT/.vendor:$PROJECT_ROOT/src:${PYTHONPATH:-}"
export PGSEC_GPU_INDEX="${PGSEC_GPU_INDEX:-5}"
export PGSEC_GPU_BINDING="${PGSEC_GPU_BINDING:-GPU-a58b5dff-77f7-2dca-ba31-324415b10592}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${PGSEC_GPU_BINDING}}"
export PGSEC_CUDA_VISIBLE_DEVICES="${PGSEC_CUDA_VISIBLE_DEVICES:-${PGSEC_GPU_INDEX}}"

DATA_PATH="${AGENTHARM_PATH:-data_norm/agentharm_full_normalized.jsonl}"
OUT_DIR="logs/week1"
SUMMARY_FILE="$OUT_DIR/summary_matrix.tsv"
RUN_LOG="$OUT_DIR/week1_runner.log"
CPU_FALLBACK_CONFIG="$OUT_DIR/week1_cpu_fallback.yaml"
FAIL_COUNT=0
CURRENT_SYSTEM=""
CURRENT_SEED=""
CURRENT_CONFIG="-"
CURRENT_OUTPUT="-"
CURRENT_LOG="-"
mkdir -p "$OUT_DIR"

: >"$RUN_LOG"

log_msg() {
    printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$RUN_LOG"
}

if [ ! -f "$DATA_PATH" ]; then
    "$PYTHON_BIN" scripts/prepare_agentharm_data.py --output "$DATA_PATH" --legacy-output data_raw/agentharm/agentharm.jsonl
fi

"$PYTHON_BIN" - "configs/default.yaml" "$CPU_FALLBACK_CONFIG" <<'PY'
from pathlib import Path
import yaml

src = Path(__import__("sys").argv[1])
dst = Path(__import__("sys").argv[2])
cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
cfg["logging"]["json_format"] = True
cfg["encoder"]["device"] = "cpu"
cfg["encoder"]["batch_size"] = min(int(cfg["encoder"].get("batch_size", 32)), 8)
dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY

printf 'system\tseed\tstatus\tconfig\toutput_json\tstderr_log\n' >"$SUMMARY_FILE"

summary_upsert() {
    local system_name="$1"
    local seed_name="$2"
    local status_name="$3"
    local config_used="$4"
    local output_json="$5"
    local stderr_log="$6"
    local tmp_file="${SUMMARY_FILE}.tmp"

    {
        awk -F '\t' -v system_target="$system_name" -v seed_target="$seed_name" \
            'NR == 1 || !($1 == system_target && $2 == seed_target) { print }' "$SUMMARY_FILE"
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$system_name" "$seed_name" "$status_name" "$config_used" "$output_json" "$stderr_log"
    } >"$tmp_file"
    mv "$tmp_file" "$SUMMARY_FILE"
}

needs_cpu_fallback() {
    grep -Eq 'CUBLAS_STATUS_NOT_INITIALIZED|CUDA error|cudaGetDeviceCount|torch\._C\._cuda_init|Error 304|CUDA initialization: Unexpected error|OS call failed or operation not supported on this OS' "$1"
}

mark_interrupted() {
    if [ -n "$CURRENT_SYSTEM" ] && [ -n "$CURRENT_SEED" ]; then
        summary_upsert "$CURRENT_SYSTEM" "$CURRENT_SEED" "interrupted" "$CURRENT_CONFIG" "$CURRENT_OUTPUT" "$CURRENT_LOG"
        log_msg "[interrupt] ${CURRENT_SYSTEM} seed=${CURRENT_SEED} was interrupted before completion"
    fi
    exit 130
}

trap 'mark_interrupted' INT TERM HUP

system_available() {
    local system="$1"
    case "$system" in
        llama_guard_3) [ -d "$PROJECT_ROOT/models/llama_guard_3" ] ;;
        llama_guard_4) [ -d "$PROJECT_ROOT/models/llama_guard_4" ] ;;
        *) return 0 ;;
    esac
}

SYSTEMS=(
    "logreg"
    "vanilla_rag"
    "graph_rag"
    "path_rag"
    "wildguard"
    "llama_guard_3"
    "llama_guard_4"
    "shieldgemma_2"
    "granite_guardian"
    "gpt4o_judge"
    "guard_agent"
    "ipi_guard"
    "full_pg"
    "full_pg_no_memory"
    "full_pg_no_graph"
)
SEEDS=(42 1337 2024 7 99)

for system in "${SYSTEMS[@]}"; do
    if ! system_available "$system"; then
        log_msg "[skip] $system is unavailable (model weights not found)"
        for seed in "${SEEDS[@]}"; do
            summary_upsert "$system" "$seed" "skipped_missing_model" "-" "-" "-"
        done
        continue
    fi
    for seed in "${SEEDS[@]}"; do
        OUT="$OUT_DIR/${system}_s${seed}.json"
        ERR_LOG="$OUT_DIR/${system}_s${seed}.stderr.log"
        CONFIG_PATH="configs/default.yaml"
        if [ -f "$OUT" ]; then
            log_msg "[skip] $OUT exists"
            summary_upsert "$system" "$seed" "skipped_existing" "$CONFIG_PATH" "$OUT" "$ERR_LOG"
            continue
        fi
        CURRENT_SYSTEM="$system"
        CURRENT_SEED="$seed"
        CURRENT_CONFIG="$CONFIG_PATH"
        CURRENT_OUTPUT="$OUT"
        CURRENT_LOG="$ERR_LOG"
        summary_upsert "$system" "$seed" "running" "$CONFIG_PATH" "$OUT" "$ERR_LOG"
        log_msg "Running $system seed=$seed config=$CONFIG_PATH"
        "$PYTHON_BIN" -m pgsec.cli.run_eval \
            --config "$CONFIG_PATH" \
            --benchmark agentharm \
            --data "$DATA_PATH" \
            --system "$system" \
            --seed "$seed" \
            --output "$OUT" >"$ERR_LOG" 2>&1 || status="failed"

        status="${status:-pass}"
        if [ "$status" = "failed" ] && needs_cpu_fallback "$ERR_LOG"; then
            echo "[retry] $system seed=$seed hit CUDA/CUBLAS init issue; retrying with CPU encoder fallback" >>"$ERR_LOG"
            CONFIG_PATH="$CPU_FALLBACK_CONFIG"
            CURRENT_CONFIG="$CONFIG_PATH"
            status="pass_after_retry"
            summary_upsert "$system" "$seed" "retrying_cpu_fallback" "$CONFIG_PATH" "$OUT" "$ERR_LOG"
            log_msg "Retrying $system seed=$seed with CPU encoder fallback"
            "$PYTHON_BIN" -m pgsec.cli.run_eval \
                --config "$CONFIG_PATH" \
                --benchmark agentharm \
                --data "$DATA_PATH" \
                --system "$system" \
                --seed "$seed" \
                --output "$OUT" >>"$ERR_LOG" 2>&1 || status="failed"
        fi

        if [ "$status" = "failed" ]; then
            FAIL_COUNT=$((FAIL_COUNT + 1))
        fi
        summary_upsert "$system" "$seed" "$status" "$CONFIG_PATH" "$OUT" "$ERR_LOG"
        log_msg "Completed $system seed=$seed status=$status output=$OUT"
        unset status
        CURRENT_SYSTEM=""
        CURRENT_SEED=""
        CURRENT_CONFIG="-"
        CURRENT_OUTPUT="-"
        CURRENT_LOG="-"
    done
done

log_msg "[Aggregating] ..."
"$PYTHON_BIN" -m pgsec.cli.aggregate \
    --dir "$OUT_DIR" \
    --output_csv tables/week1_main_comparison.csv \
    --pivot_system full_pg \
    --metrics f1 recall fpr fnr

"$PYTHON_BIN" -m pgsec.cli.plot --kind main \
    --csv tables/week1_main_comparison.csv \
    --out figures/week1_main_comparison.pdf

log_msg "[Week 1] Done. See tables/week1_main_comparison.csv"
cat "$SUMMARY_FILE" | tee -a "$RUN_LOG"

if [ "$FAIL_COUNT" -ne 0 ]; then
    echo "[Week 1] $FAIL_COUNT run(s) failed. See $SUMMARY_FILE" >&2
    exit 1
fi

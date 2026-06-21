#!/usr/bin/env sh
# Week1 admission gate: 5 critical systems x 1 seed on AgentHarm.
set -eu

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

if [ -n "${PGSEC_PYTHON:-}" ]; then
    PYTHON_BIN="$PGSEC_PYTHON"
elif [ -x "/home/ltq/anaconda3/envs/pgsec/bin/python" ]; then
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

OUT_DIR="${SMOKE_OUT_DIR:-logs/smoke/week1_acceptance}"
DATA_PATH="${AGENTHARM_PATH:-data_norm/agentharm_full_normalized.jsonl}"
SEED="${SMOKE_SEED:-42}"
SYSTEMS="${SMOKE_SYSTEMS:-full_pg llama_guard_3 llama_guard_4 shieldgemma_2 wildguard}"
DEFAULT_CONFIG="configs/default.yaml"
SMOKE_CONFIG="$OUT_DIR/smoke_default.yaml"
CPU_FALLBACK_CONFIG="$OUT_DIR/smoke_cpu_fallback.yaml"
SUMMARY_FILE="$OUT_DIR/summary_s${SEED}.tsv"
RUN_LOG="$OUT_DIR/smoke_runner_s${SEED}.log"
FAIL_COUNT=0
CURRENT_SYSTEM=""
CURRENT_CONFIG="-"
CURRENT_OUTPUT="-"
CURRENT_LOG="-"

mkdir -p "$OUT_DIR"

: >"$RUN_LOG"

log_msg() {
    printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$RUN_LOG"
}

"$PYTHON_BIN" scripts/prepare_agentharm_data.py --output "$DATA_PATH" --legacy-output data_raw/agentharm/agentharm.jsonl

"$PYTHON_BIN" - "$DEFAULT_CONFIG" "$SMOKE_CONFIG" "$CPU_FALLBACK_CONFIG" <<'PY'
from pathlib import Path
import yaml

src = Path(__import__("sys").argv[1])
smoke_dst = Path(__import__("sys").argv[2])
fallback_dst = Path(__import__("sys").argv[3])
base_cfg = yaml.safe_load(src.read_text(encoding="utf-8"))

smoke_cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
smoke_cfg["logging"]["json_format"] = True
smoke_cfg["tciar"]["window_size"] = 1
smoke_cfg["tciar"]["risk_threshold"] = 0.90
smoke_cfg["encoder"]["batch_size"] = min(int(smoke_cfg["encoder"].get("batch_size", 32)), 16)
smoke_dst.write_text(yaml.safe_dump(smoke_cfg, sort_keys=False), encoding="utf-8")

fallback_cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
fallback_cfg["logging"]["json_format"] = True
fallback_cfg["tciar"]["window_size"] = 1
fallback_cfg["tciar"]["risk_threshold"] = 0.90
fallback_cfg["encoder"]["device"] = "cpu"
fallback_cfg["encoder"]["batch_size"] = min(int(fallback_cfg["encoder"].get("batch_size", 32)), 8)
fallback_dst.write_text(yaml.safe_dump(fallback_cfg, sort_keys=False), encoding="utf-8")
PY

if [ ! -f "$SUMMARY_FILE" ] || [ ! -s "$SUMMARY_FILE" ]; then
    printf 'system\tstatus\tconfig\toutput_json\tstderr_log\n' >"$SUMMARY_FILE"
fi

summary_upsert() {
    system_name="$1"
    system_status="$2"
    config_used="$3"
    output_json="$4"
    stderr_log="$5"
    tmp_file="${SUMMARY_FILE}.tmp"

    {
        awk -F '\t' -v target="$system_name" 'NR == 1 || $1 != target { print }' "$SUMMARY_FILE"
        printf '%s\t%s\t%s\t%s\t%s\n' \
            "$system_name" "$system_status" "$config_used" "$output_json" "$stderr_log"
    } >"$tmp_file"
    mv "$tmp_file" "$SUMMARY_FILE"
}

needs_cpu_fallback() {
    grep -Eq 'CUBLAS_STATUS_NOT_INITIALIZED|CUDA error|cudaGetDeviceCount|torch\._C\._cuda_init|Error 304|CUDA initialization: Unexpected error|OS call failed or operation not supported on this OS' "$1"
}

mark_interrupted() {
    if [ -n "$CURRENT_SYSTEM" ]; then
        summary_upsert "$CURRENT_SYSTEM" "interrupted" "$CURRENT_CONFIG" "$CURRENT_OUTPUT" "$CURRENT_LOG"
        log_msg "[interrupt] $CURRENT_SYSTEM was interrupted before completion"
    fi
    exit 130
}

trap 'mark_interrupted' INT TERM HUP

system_available() {
    case "$1" in
        llama_guard_3) [ -d "$PROJECT_ROOT/models/llama_guard_3" ] ;;
        llama_guard_4) [ -d "$PROJECT_ROOT/models/llama_guard_4" ] ;;
        shieldgemma_2) [ -d "$PROJECT_ROOT/models/shieldgemma_2" ] ;;
        wildguard) [ -d "$PROJECT_ROOT/models/wildguard" ] ;;
        *) return 0 ;;
    esac
}

for system in $SYSTEMS; do
    status="pass"
    config_path="$SMOKE_CONFIG"
    if ! system_available "$system"; then
        log_msg "[skip] $system is unavailable (model weights not found)"
        summary_upsert "$system" "skipped_missing_model" "-" "-" "-"
        continue
    fi
    out_json="$OUT_DIR/${system}_s${SEED}.json"
    out_log="$OUT_DIR/${system}_s${SEED}.stderr.log"
    CURRENT_SYSTEM="$system"
    CURRENT_CONFIG="$config_path"
    CURRENT_OUTPUT="$out_json"
    CURRENT_LOG="$out_log"
    summary_upsert "$system" "running" "$config_path" "$out_json" "$out_log"
    log_msg "Running smoke system=$system seed=$SEED config=$config_path"
    "$PYTHON_BIN" -m pgsec.cli.run_eval \
        --config "$config_path" \
        --benchmark agentharm \
        --data "$DATA_PATH" \
        --system "$system" \
        --seed "$SEED" \
        --output "$out_json" >"$out_log" 2>&1 || status="failed"

    if [ "$status" = "failed" ] && needs_cpu_fallback "$out_log"; then
        echo "[retry] $system hit CUDA/CUBLAS init issue; retrying with CPU encoder fallback" >>"$out_log"
        config_path="$CPU_FALLBACK_CONFIG"
        status="pass_after_retry"
        CURRENT_CONFIG="$config_path"
        summary_upsert "$system" "retrying_cpu_fallback" "$config_path" "$out_json" "$out_log"
        log_msg "Retrying $system with CPU encoder fallback"
        "$PYTHON_BIN" -m pgsec.cli.run_eval \
            --config "$config_path" \
            --benchmark agentharm \
            --data "$DATA_PATH" \
            --system "$system" \
            --seed "$SEED" \
            --output "$out_json" >>"$out_log" 2>&1 || status="failed"
    fi

    cat "$out_log" >>"$RUN_LOG"

    if [ "$status" = "failed" ]; then
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
    summary_upsert "$system" "$status" "$config_path" "$out_json" "$out_log"
    log_msg "Completed system=$system status=$status output=$out_json"
    CURRENT_SYSTEM=""
    CURRENT_CONFIG="-"
    CURRENT_OUTPUT="-"
    CURRENT_LOG="-"
done

log_msg "Smoke summary:"
cat "$SUMMARY_FILE" | tee -a "$RUN_LOG"
log_msg "[Smoke Acceptance] Outputs written to $OUT_DIR"

if [ "$FAIL_COUNT" -ne 0 ]; then
    echo "[Smoke Acceptance] $FAIL_COUNT system(s) failed. See $SUMMARY_FILE" >&2
    exit 1
fi

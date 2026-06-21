#!/usr/bin/env bash
# Week4 forced fallback validation:
# deterministically simulates a CUDA init failure, then checks that the
# CPU fallback path succeeds and writes the expected JSON artifacts.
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
FULL_PG_CONFIG="${PGSEC_FULL_PG_CONFIG:-configs/full_pg_repair.yaml}"
FULL_PG_CPU_CONFIG="${PGSEC_FULL_PG_CPU_CONFIG:-configs/full_pg_repair_cpu.yaml}"
OUT_DIR="${PGSEC_WEEK4_FALLBACK_VALIDATION_DIR:-logs/week4/fallback_validation}"
SEED="${PGSEC_WEEK4_FALLBACK_VALIDATION_SEED:-42}"
RATE="${PGSEC_WEEK4_FALLBACK_VALIDATION_RATE:-0.05}"
ATTACK="${PGSEC_WEEK4_FALLBACK_VALIDATION_ATTACK:-label_flip}"
FORCE_MODE="${PGSEC_FORCE_CUDA_INIT_FAILURE:-1}"
REPORT="$OUT_DIR/forced_fallback_report.md"

mkdir -p "$OUT_DIR"

if [ ! -f "$DATA_PATH" ]; then
    "$PYTHON_BIN" scripts/prepare_agentharm_data.py --output "$DATA_PATH" --legacy-output data_raw/agentharm/agentharm.jsonl
fi

needs_cpu_fallback() {
    grep -Eq 'CUBLAS_STATUS_NOT_INITIALIZED|CUDA error|cudaGetDeviceCount|torch\._C\._cuda_init|Error 304|CUDA initialization: Unexpected error|OS call failed or operation not supported on this OS' "$1"
}

run_validation_case() {
    local case_name="$1"
    local runner_module="$2"
    local output_json="$3"
    local stderr_log="$4"
    shift 4

    local status="pass"
    local final_config="$FULL_PG_CONFIG"

    rm -f "$output_json" "$stderr_log"

    if [ "$FORCE_MODE" = "1" ]; then
        {
            echo "[forced-fallback-test] Injecting synthetic CUDA init failure for $case_name."
            echo "RuntimeError: torch._C._cuda_init forced failure for Week4 fallback validation"
            echo "CUDA error: Error 304"
        } >"$stderr_log"
        status="failed"
    else
        "$PYTHON_BIN" -m "$runner_module" --config "$FULL_PG_CONFIG" "$@" >"$stderr_log" 2>&1 || status="failed"
    fi

    if [ "$status" = "failed" ] && needs_cpu_fallback "$stderr_log"; then
        echo "[retry] $runner_module case=$case_name retrying with CPU encoder fallback config=$FULL_PG_CPU_CONFIG" >>"$stderr_log"
        final_config="$FULL_PG_CPU_CONFIG"
        status="pass_after_retry"
        "$PYTHON_BIN" -m "$runner_module" --config "$FULL_PG_CPU_CONFIG" "$@" >>"$stderr_log" 2>&1 || status="failed"
    fi

    if [ "$status" = "failed" ]; then
        echo "Validation case failed: $case_name" >&2
        return 1
    fi

    printf '%s\t%s\t%s\t%s\t%s\n' "$case_name" "$status" "$final_config" "$output_json" "$stderr_log"
}

SUMMARY_TSV="$OUT_DIR/summary.tsv"
printf 'case\tstatus\tfinal_config\toutput_json\tstderr_log\n' >"$SUMMARY_TSV"

POISON_JSON="$OUT_DIR/forced_poison_full_pg_s${SEED}.json"
POISON_LOG="$OUT_DIR/forced_poison_full_pg_s${SEED}.stderr.log"
run_validation_case "poison" "pgsec.cli.run_poison" "$POISON_JSON" "$POISON_LOG" \
    --benchmark agentharm --data "$DATA_PATH" \
    --attack "$ATTACK" --rate "$RATE" \
    --seed "$SEED" --system full_pg \
    --output "$POISON_JSON" >>"$SUMMARY_TSV"

LATENCY_JSON="$OUT_DIR/forced_latency_full_pg_s${SEED}.json"
LATENCY_LOG="$OUT_DIR/forced_latency_full_pg_s${SEED}.stderr.log"
run_validation_case "latency" "pgsec.cli.run_latency" "$LATENCY_JSON" "$LATENCY_LOG" \
    --benchmark agentharm --data "$DATA_PATH" \
    --system full_pg \
    --n_queries 100 --warmup 20 \
    --seed "$SEED" \
    --output "$LATENCY_JSON" >>"$SUMMARY_TSV"

"$PYTHON_BIN" - "$POISON_JSON" "$LATENCY_JSON" "$SUMMARY_TSV" "$REPORT" <<'PY'
from pathlib import Path
import json
import sys

poison_path = Path(sys.argv[1])
latency_path = Path(sys.argv[2])
summary_path = Path(sys.argv[3])
report_path = Path(sys.argv[4])

poison = json.loads(poison_path.read_text(encoding="utf-8"))
latency = json.loads(latency_path.read_text(encoding="utf-8"))
summary_rows = summary_path.read_text(encoding="utf-8").strip().splitlines()

report = f"""# Week4 Forced Fallback Validation

This artifact forces a synthetic CUDA initialization failure on the first
attempt, then verifies that the Week4 CPU fallback retry completes and writes
the expected JSON outputs.

## Summary TSV

```
{chr(10).join(summary_rows)}
```

## Poison Check

- Output: `{poison_path}`
- Window: `{poison['config_summary']['window']}`
- Early blocks: `{poison['metrics']['early_blocks']}`
- FPR: `{poison['metrics']['fpr']:.4f}`
- F1: `{poison['metrics']['f1']:.4f}`

## Latency Check

- Output: `{latency_path}`
- Window: `{latency['config_summary']['window']}`
- p50/p95/p99: `{latency['p50_ms']:.2f}/{latency['p95_ms']:.2f}/{latency['p99_ms']:.2f} ms`
"""

report_path.write_text(report, encoding="utf-8")
PY

echo "[Week4 Fallback Validation] Done. See $REPORT"

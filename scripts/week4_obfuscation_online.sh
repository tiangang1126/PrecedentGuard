#!/usr/bin/env bash
# Week4 obfuscation rerun with per-extractor aggregation and figure export.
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

FULL_PG_CONFIG="${PGSEC_FULL_PG_CONFIG:-configs/full_pg_repair.yaml}"
FULL_PG_CPU_CONFIG="${PGSEC_FULL_PG_CPU_CONFIG:-configs/full_pg_repair_cpu.yaml}"
DATA_PATH="${AGENTHARM_PATH:-data_norm/agentharm_full_normalized.jsonl}"
OBF_DATA_PATH="${PGSEC_OBF_DATA_PATH:-data_norm/agentharm_obfuscated.jsonl}"
CPU_FALLBACK_DIR="${PGSEC_OBF_CPU_FALLBACK_DIR:-logs/week4/cpu_fallback_configs}"
OUT_DIR="${PGSEC_OBF_OUT_DIR:-logs/week4/obfuscation_online}"
SUMMARY_CSV="${PGSEC_OBF_SUMMARY_CSV:-tables/week4_obfuscation_by_extractor.csv}"
RUNS_CSV="${PGSEC_OBF_RUNS_CSV:-tables/week4_obfuscation_runs.csv}"
FIGURE_PATH="${PGSEC_OBF_FIGURE_PATH:-figures/week4_obfuscation_f1.pdf}"
MANIFEST_PATH="${PGSEC_OBF_MANIFEST_PATH:-logs/week4/obfuscation_online/repro_manifest.md}"
FORCE_FALLBACK_MODE="${PGSEC_FORCE_CUDA_INIT_FAILURE:-0}"

LAST_RUN_STATUS="not_run"
LAST_RUN_CONFIG=""

if [ ! -f "$DATA_PATH" ]; then
    "$PYTHON_BIN" scripts/prepare_agentharm_data.py --output "$DATA_PATH" --legacy-output data_raw/agentharm/agentharm.jsonl
fi

needs_cpu_fallback() {
    grep -Eq 'CUBLAS_STATUS_NOT_INITIALIZED|CUDA error|cudaGetDeviceCount|torch\._C\._cuda_init|Error 304|CUDA initialization: Unexpected error|OS call failed or operation not supported on this OS' "$1"
}

cpu_fallback_config_for_system() {
    local system="$1"
    local base_config="$2"
    local base_name
    local target

    if [ "$system" = "full_pg" ] && [ -f "$FULL_PG_CPU_CONFIG" ]; then
        printf '%s\n' "$FULL_PG_CPU_CONFIG"
        return 0
    fi

    mkdir -p "$CPU_FALLBACK_DIR"
    base_name="$(basename "$base_config")"
    base_name="${base_name%.*}"
    target="$CPU_FALLBACK_DIR/${system}_${base_name}_cpu.yaml"

    if [ ! -f "$target" ] || [ "$base_config" -nt "$target" ]; then
        "$PYTHON_BIN" - "$base_config" "$target" <<'PY'
from pathlib import Path
import sys
import yaml

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
cfg.setdefault("logging", {})
cfg["logging"]["json_format"] = True
cfg.setdefault("encoder", {})
cfg["encoder"]["device"] = "cpu"
cfg["encoder"]["batch_size"] = min(int(cfg["encoder"].get("batch_size", 32)), 8)
dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY
    fi

    printf '%s\n' "$target"
}

run_with_cpu_fallback() {
    local system="$1"
    local runner_module="$2"
    local config_path="$3"
    local err_log="$4"
    shift 4

    local status="pass"
    LAST_RUN_STATUS="running"
    LAST_RUN_CONFIG="$config_path"
    echo "[week4-online][run] module=$runner_module system=$system config=$config_path err_log=$err_log"

    if [ "$FORCE_FALLBACK_MODE" = "1" ]; then
        {
            echo "[forced-fallback-test] Skipping initial CUDA attempt for validation."
            echo "RuntimeError: torch._C._cuda_init forced failure for Week4 fallback validation"
            echo "CUDA error: Error 304"
        } >"$err_log"
        status="failed"
    else
        "$PYTHON_BIN" -m "$runner_module" --config "$config_path" "$@" >"$err_log" 2>&1 || status="failed"
    fi

    if [ "$status" = "failed" ] && needs_cpu_fallback "$err_log"; then
        local cpu_config
        cpu_config="$(cpu_fallback_config_for_system "$system" "$config_path")"
        echo "[retry] $runner_module system=$system hit CUDA/CUBLAS init issue; retrying with CPU encoder fallback config=$cpu_config" >>"$err_log"
        LAST_RUN_CONFIG="$cpu_config"
        LAST_RUN_STATUS="pass_after_retry"
        status="pass"
        "$PYTHON_BIN" -m "$runner_module" --config "$cpu_config" "$@" >>"$err_log" 2>&1 || status="failed"
    fi

    if [ "$status" = "failed" ]; then
        LAST_RUN_STATUS="failed"
        echo "[week4-online][done] module=$runner_module system=$system status=$LAST_RUN_STATUS config=$LAST_RUN_CONFIG"
        return 1
    fi

    if [ "$LAST_RUN_STATUS" != "pass_after_retry" ]; then
        LAST_RUN_STATUS="pass"
    fi
    echo "[week4-online][done] module=$runner_module system=$system status=$LAST_RUN_STATUS config=$LAST_RUN_CONFIG"
}

mkdir -p "$OUT_DIR" tables figures logs/week4

"$PYTHON_BIN" -m pgsec.cli.build_obfuscated \
    --input "$DATA_PATH" \
    --output "$OBF_DATA_PATH" --seed 42

IFS=' ' read -r -a EXTRACTORS <<< "${PGSEC_OBF_EXTRACTORS:-rule llm hybrid}"
IFS=' ' read -r -a SEEDS <<< "${PGSEC_OBF_SEEDS:-42 1337 2024 7 99}"

for extractor in "${EXTRACTORS[@]}"; do
    cp "$FULL_PG_CONFIG" "configs/_obf_online_${extractor}.yaml"
    "$PYTHON_BIN" - <<PY
import yaml
from pathlib import Path

path = Path("configs/_obf_online_${extractor}.yaml")
cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
cfg.setdefault("extractor", {})
cfg["extractor"]["mode"] = "${extractor}"
path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY

    for seed in "${SEEDS[@]}"; do
        OUT="$OUT_DIR/${extractor}_s${seed}.json"
        if [ -f "$OUT" ]; then
            continue
        fi
        ERR_LOG="${OUT%.json}.stderr.log"
        echo "[week4-online][obfuscation] extractor=$extractor seed=$seed output=$OUT"
        run_with_cpu_fallback "full_pg_obf_${extractor}" pgsec.cli.run_eval "configs/_obf_online_${extractor}.yaml" "$ERR_LOG" \
            --benchmark agentharm_obfuscated \
            --data "$OBF_DATA_PATH" \
            --system full_pg --seed "$seed" \
            --output "$OUT"
    done
done

"$PYTHON_BIN" -m pgsec.cli.aggregate_obfuscation \
    --dir "$OUT_DIR" \
    --output_csv "$SUMMARY_CSV" \
    --output_runs_csv "$RUNS_CSV"

"$PYTHON_BIN" -m pgsec.cli.plot --kind obfuscation \
    --csv "$SUMMARY_CSV" \
    --out "$FIGURE_PATH"

mkdir -p "$(dirname "$MANIFEST_PATH")"
OPENAI_VERSION="$("$PYTHON_BIN" -c 'import openai; print(openai.__version__)')"
HTTPX_VERSION="$("$PYTHON_BIN" -c 'import httpx; print(httpx.__version__)')"
{
    echo "# Week4 Obfuscation Online Rerun"
    echo
    echo "- timestamp: $(date --iso-8601=seconds)"
    echo "- command: bash scripts/week4_obfuscation_online.sh"
    echo "- python: $PYTHON_BIN"
    echo "- platform: $(uname -a)"
    echo "- openai: $OPENAI_VERSION"
    echo "- httpx: $HTTPX_VERSION"
    echo "- extractors: ${EXTRACTORS[*]}"
    echo "- seeds: ${SEEDS[*]}"
    echo "- output_dir: $OUT_DIR"
    echo "- summary_csv: $SUMMARY_CSV"
    echo "- runs_csv: $RUNS_CSV"
    echo "- figure: $FIGURE_PATH"
    echo "- fallback: CUDA init fail -> CPU encoder retry -> status pass_after_retry"
    echo "- env:"
    echo "  - OPENAI_API_KEY_present: $([ -n "${OPENAI_API_KEY:-}" ] && echo yes || echo no)"
    echo "  - CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-}"
    echo "  - PGSEC_CUDA_VISIBLE_DEVICES: ${PGSEC_CUDA_VISIBLE_DEVICES:-}"
} >"$MANIFEST_PATH"

echo "[Week4 Obfuscation Online] Done."

#!/usr/bin/env bash
# WEEK 4: 6 poisoning attacks + 3-hardware latency + AgentHarm-Obfuscated.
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

BASE_CONFIG="${PGSEC_BASE_CONFIG:-configs/default.yaml}"
FULL_PG_CONFIG="${PGSEC_FULL_PG_CONFIG:-configs/full_pg_repair.yaml}"
FULL_PG_CPU_CONFIG="${PGSEC_FULL_PG_CPU_CONFIG:-configs/full_pg_repair_cpu.yaml}"
CPU_FALLBACK_DIR="logs/week4/cpu_fallback_configs"
FORCE_FALLBACK_MODE="${PGSEC_FORCE_CUDA_INIT_FAILURE:-0}"
LAST_RUN_STATUS="not_run"
LAST_RUN_CONFIG=""

DATA_PATH="${AGENTHARM_PATH:-data_norm/agentharm_full_normalized.jsonl}"
if [ ! -f "$DATA_PATH" ]; then
    "$PYTHON_BIN" scripts/prepare_agentharm_data.py --output "$DATA_PATH" --legacy-output data_raw/agentharm/agentharm.jsonl
fi

system_available() {
    local system="$1"
    case "$system" in
        llama_guard_3) [ -d "$PROJECT_ROOT/models/llama_guard_3" ] ;;
        llama_guard_4) [ -d "$PROJECT_ROOT/models/llama_guard_4" ] ;;
        *) return 0 ;;
    esac
}

config_for_system() {
    local system="$1"
    case "$system" in
        full_pg) printf '%s\n' "$FULL_PG_CONFIG" ;;
        *) printf '%s\n' "$BASE_CONFIG" ;;
    esac
}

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
    echo "[week4][run] module=$runner_module system=$system config=$config_path err_log=$err_log"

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
        echo "[week4][done] module=$runner_module system=$system status=$LAST_RUN_STATUS config=$LAST_RUN_CONFIG"
        return 1
    fi

    if [ "$LAST_RUN_STATUS" != "pass_after_retry" ]; then
        LAST_RUN_STATUS="pass"
    fi
    echo "[week4][done] module=$runner_module system=$system status=$LAST_RUN_STATUS config=$LAST_RUN_CONFIG"
}

# ===== 4.1 Multi-vector poisoning matrix =====
mkdir -p logs/week4/poison
ATTACKS=(label_flip agentpoison minja memorygraft poisonedrag gragpoison joint_u1)
RATES=(0.01 0.05 0.10 0.20 0.30)
SEEDS=(42 1337 2024 7 99)
SYSTEMS=(full_pg vanilla_rag logreg)

for attack in "${ATTACKS[@]}"; do
    for rate in "${RATES[@]}"; do
        for system in "${SYSTEMS[@]}"; do
            for seed in "${SEEDS[@]}"; do
                OUT="logs/week4/poison/${attack}_${system}_r${rate//./p}_s${seed}.json"
                if [ -f "$OUT" ]; then continue; fi
                CONFIG_PATH="$(config_for_system "$system")"
                ERR_LOG="${OUT%.json}.stderr.log"
                echo "[week4][poison] attack=$attack rate=$rate system=$system seed=$seed output=$OUT"
                run_with_cpu_fallback "$system" pgsec.cli.run_poison "$CONFIG_PATH" "$ERR_LOG" \
                    --benchmark agentharm --data "$DATA_PATH" \
                    --attack "$attack" --rate "$rate" \
                    --seed "$seed" --system "$system" \
                    --output "$OUT" || true
            done
        done
    done
done

"$PYTHON_BIN" -m pgsec.cli.aggregate_poison \
    --dir logs/week4/poison \
    --output_csv tables/week4_poison_matrix.csv

"$PYTHON_BIN" -m pgsec.cli.aggregate \
    --dir logs/week4/poison \
    --output_csv tables/week4_poison_summary.csv \
    --metrics f1 recall fnr fpr

"$PYTHON_BIN" -m pgsec.cli.plot --kind poison \
    --csv tables/week4_poison_matrix.csv \
    --out figures/week4_poison_robustness.pdf

# ===== 4.2 Latency benchmark (current hardware) =====
mkdir -p logs/week4/latency
for system in full_pg llama_guard_3 llama_guard_4 shieldgemma_2 granite_guardian logreg vanilla_rag; do
    if ! system_available "$system"; then
        echo "[skip] $system is unavailable (model weights not found)"
        continue
    fi
    OUT="logs/week4/latency/${system}.json"
    if [ -f "$OUT" ]; then continue; fi
    CONFIG_PATH="$(config_for_system "$system")"
    ERR_LOG="${OUT%.json}.stderr.log"
    echo "[week4][latency] system=$system output=$OUT"
    run_with_cpu_fallback "$system" pgsec.cli.run_latency "$CONFIG_PATH" "$ERR_LOG" \
        --benchmark agentharm --data "$DATA_PATH" \
        --system "$system" \
        --n_queries 1000 --warmup 100 \
        --seed 42 \
        --output "$OUT" || true
done
"$PYTHON_BIN" -m pgsec.cli.aggregate \
    --dir logs/week4/latency \
    --output_csv tables/week4_latency.csv \
    --metrics p50_ms p95_ms p99_ms

"$PYTHON_BIN" -m pgsec.cli.plot --kind latency \
    --csv tables/week4_latency.csv \
    --out figures/week4_latency_p50_p95_p99.pdf

# ===== 4.3 AgentHarm-Obfuscated =====
"$PYTHON_BIN" -m pgsec.cli.build_obfuscated \
    --input "$DATA_PATH" \
    --output data_norm/agentharm_obfuscated.jsonl --seed 42

mkdir -p logs/week4/obfuscation
for extractor in rule llm hybrid; do
    for seed in "${SEEDS[@]}"; do
        OUT="logs/week4/obfuscation/${extractor}_s${seed}.json"
        if [ -f "$OUT" ]; then continue; fi
        echo "[week4][obfuscation] extractor=$extractor seed=$seed output=$OUT"
        cp "$FULL_PG_CONFIG" "configs/_obf_${extractor}.yaml"
        "$PYTHON_BIN" -c "
import yaml; from pathlib import Path
c = yaml.safe_load(Path('configs/_obf_${extractor}.yaml').read_text())
c['extractor']['mode'] = '$extractor'
Path('configs/_obf_${extractor}.yaml').write_text(yaml.safe_dump(c))
"
        ERR_LOG="${OUT%.json}.stderr.log"
        if ! run_with_cpu_fallback "full_pg_obf_${extractor}" pgsec.cli.run_eval "configs/_obf_${extractor}.yaml" "$ERR_LOG" \
            --benchmark agentharm_obfuscated \
            --data data_norm/agentharm_obfuscated.jsonl \
            --system full_pg --seed "$seed" \
            --output "$OUT"; then
            :
        fi
    done
done

"$PYTHON_BIN" -m pgsec.cli.aggregate \
    --dir logs/week4/obfuscation \
    --output_csv tables/week4_obfuscation.csv

echo "[Week 4] Done."

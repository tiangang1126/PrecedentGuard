#!/usr/bin/env bash
# Launch reproducible PrecedentGuard jobs via nohup + screen on GPU#5.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

STAGE="${1:-smoke}"
ENV_PREFIX="${PGSEC_ENV_PREFIX:-/home/ltq/anaconda3/envs/pgsec}"
GPU_INDEX="${PGSEC_GPU_INDEX:-5}"
GPU_BINDING="${PGSEC_GPU_BINDING:-GPU-a58b5dff-77f7-2dca-ba31-324415b10592}"
RUN_TS="$(date +%Y%m%d_%H%M%S)"
SCREEN_NAME="${SCREEN_NAME:-pg_${STAGE}}"

mkdir -p logs/run_meta logs/download logs/week1 logs/week2 logs/week3 logs/week4 logs/week5 logs/week6 logs/smoke/week1_acceptance tables figures release data_norm

case "$STAGE" in
    monitor)
        STAGE_LOG="logs/run_meta/${SCREEN_NAME}_${RUN_TS}.log"
        INNER_COMMAND=$(cat <<'EOF'
while true; do
    echo "===== \$(date) ====="
    nvidia-smi -i "${GPU_INDEX}" || nvidia-smi || true
    echo
    sleep 60
done
EOF
)
        ;;
    smoke)
        STAGE_LOG="logs/smoke/week1_acceptance/${SCREEN_NAME}_${RUN_TS}.log"
        INNER_COMMAND="python scripts/prepare_agentharm_data.py && bash scripts/week1_smoke_acceptance.sh"
        ;;
    week1)
        STAGE_LOG="logs/week1/${SCREEN_NAME}_${RUN_TS}.log"
        INNER_COMMAND="python scripts/prepare_agentharm_data.py && bash scripts/week1_main_matrix.sh"
        ;;
    week2)
        STAGE_LOG="logs/week2/${SCREEN_NAME}_${RUN_TS}.log"
        INNER_COMMAND="python scripts/prepare_agentharm_data.py && bash scripts/week2_ood_fpr.sh"
        ;;
    week3)
        STAGE_LOG="logs/week3/${SCREEN_NAME}_${RUN_TS}.log"
        INNER_COMMAND="python scripts/prepare_agentharm_data.py && bash scripts/week3_ablation.sh"
        ;;
    week4)
        STAGE_LOG="logs/week4/${SCREEN_NAME}_${RUN_TS}.log"
        INNER_COMMAND="python scripts/prepare_agentharm_data.py && bash scripts/week4_poison_latency.sh"
        ;;
    week5)
        STAGE_LOG="logs/week5/${SCREEN_NAME}_${RUN_TS}.log"
        INNER_COMMAND="bash scripts/week5_annotation_rewrite.sh"
        ;;
    week6)
        STAGE_LOG="logs/week6/${SCREEN_NAME}_${RUN_TS}.log"
        INNER_COMMAND="bash scripts/week6_release.sh"
        ;;
    full)
        STAGE_LOG="logs/run_meta/${SCREEN_NAME}_${RUN_TS}.log"
        INNER_COMMAND="python scripts/prepare_agentharm_data.py && bash scripts/run_full_experiment.sh"
        ;;
    *)
        echo "Usage: bash scripts/launch_screen_nohup.sh {monitor|smoke|week1|week2|week3|week4|week5|week6|full}" >&2
        exit 1
        ;;
esac

RUNNER="logs/run_meta/${SCREEN_NAME}_${RUN_TS}.runner.sh"
cat >"$RUNNER" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export PROJECT_ROOT="$PROJECT_ROOT"
export PGSEC_ENV_PREFIX="$ENV_PREFIX"
export PGSEC_GPU_INDEX="$GPU_INDEX"
export GPU_INDEX="$GPU_INDEX"
export PGSEC_GPU_BINDING="$GPU_BINDING"
export CUDA_VISIBLE_DEVICES="$GPU_BINDING"
export PGSEC_CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export SMOKE_OUT_DIR="${SMOKE_OUT_DIR:-}"
export SMOKE_SYSTEMS="${SMOKE_SYSTEMS:-}"
export SMOKE_SEED="${SMOKE_SEED:-}"
export PYTHONPATH="$PROJECT_ROOT/.vendor:$PROJECT_ROOT/src:\${PYTHONPATH:-}"
cd "$PROJECT_ROOT"
{
    echo "===== PRECEDENTGUARD STAGE START ====="
    echo "stage=$STAGE"
    echo "screen_name=$SCREEN_NAME"
    echo "run_ts=$RUN_TS"
    date
    hostname || true
    whoami || true
    pwd
    echo "gpu_index=$GPU_INDEX"
    echo "gpu_binding=$GPU_BINDING"
    echo
    echo "===== GPU SNAPSHOT ====="
    nvidia-smi -i "$GPU_INDEX" || nvidia-smi || true
    echo
    echo "===== DISK SNAPSHOT ====="
    df -h "$PROJECT_ROOT" || true
    echo
    echo "===== GIT SNAPSHOT ====="
    git rev-parse HEAD 2>/dev/null || true
    git status --short 2>/dev/null || true
    echo
    echo "===== COMMAND ====="
    printf '%s\n' "$INNER_COMMAND"
    echo
    conda run -p "$ENV_PREFIX" bash -lc '$INNER_COMMAND'
    echo
    echo "===== PRECEDENTGUARD STAGE DONE ====="
    date
} 2>&1 | tee -a "$STAGE_LOG"
EOF
chmod +x "$RUNNER"

nohup screen -dmS "$SCREEN_NAME" bash "$RUNNER" >/dev/null 2>&1 &

echo "screen session started: $SCREEN_NAME"
echo "stage: $STAGE"
echo "log: $STAGE_LOG"
echo "runner: $RUNNER"
echo "attach: screen -r $SCREEN_NAME"
echo "list: screen -ls"

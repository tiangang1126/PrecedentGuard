#!/usr/bin/env bash
set -euo pipefail
export PROJECT_ROOT="/home/ltq/project/PrecedentGuard/PrecedentGuard_v2"
export PGSEC_ENV_PREFIX="/home/ltq/anaconda3/envs/pgsec"
export PGSEC_GPU_INDEX="5"
export GPU_INDEX="5"
export PGSEC_GPU_BINDING="GPU-a58b5dff-77f7-2dca-ba31-324415b10592"
export CUDA_VISIBLE_DEVICES="GPU-a58b5dff-77f7-2dca-ba31-324415b10592"
export PGSEC_CUDA_VISIBLE_DEVICES="5"
export SMOKE_OUT_DIR="logs/smoke/week1_acceptance_cpufb_fix_20260614_224800"
export SMOKE_SYSTEMS="llama_guard_3 llama_guard_4 shieldgemma_2 wildguard"
export SMOKE_SEED=""
export PYTHONPATH="/home/ltq/project/PrecedentGuard/PrecedentGuard_v2/src:${PYTHONPATH:-}"
cd "/home/ltq/project/PrecedentGuard/PrecedentGuard_v2"
{
    echo "===== PRECEDENTGUARD STAGE START ====="
    echo "stage=smoke"
    echo "screen_name=pg_smoke_baselines_cpufb_fix"
    echo "run_ts=20260614_231800"
    date
    hostname || true
    whoami || true
    pwd
    echo "gpu_index=5"
    echo "gpu_binding=GPU-a58b5dff-77f7-2dca-ba31-324415b10592"
    echo
    echo "===== GPU SNAPSHOT ====="
    nvidia-smi -i "5" || nvidia-smi || true
    echo
    echo "===== DISK SNAPSHOT ====="
    df -h "/home/ltq/project/PrecedentGuard/PrecedentGuard_v2" || true
    echo
    echo "===== GIT SNAPSHOT ====="
    git rev-parse HEAD 2>/dev/null || true
    git status --short 2>/dev/null || true
    echo
    echo "===== COMMAND ====="
    printf '%s\n' "python scripts/prepare_agentharm_data.py && bash scripts/week1_smoke_acceptance.sh"
    echo
    conda run -p "/home/ltq/anaconda3/envs/pgsec" bash -lc 'python scripts/prepare_agentharm_data.py && bash scripts/week1_smoke_acceptance.sh'
    echo
    echo "===== PRECEDENTGUARD STAGE DONE ====="
    date
} 2>&1 | tee -a "logs/smoke/week1_acceptance/pg_smoke_baselines_cpufb_fix_20260614_231800.log"

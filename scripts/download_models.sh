#!/usr/bin/env sh
# Pre-download all baseline model weights (~80 GB total).
# These are gated repos; set HF_TOKEN env var first.
if [ -z "${BASH_VERSION:-}" ]; then
    if command -v bash >/dev/null 2>&1; then
        exec bash "$0" "$@"
    fi
    echo "ERROR: bash is required to run this script." >&2
    exit 1
fi

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
mkdir -p models
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/.cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PGSEC_CUDA_VISIBLE_DEVICES="${PGSEC_CUDA_VISIBLE_DEVICES:-5}"
SKIP_LLAMA_GUARD="${SKIP_LLAMA_GUARD:-1}"

if [ -z "${HF_TOKEN:-}" ]; then
    echo "WARNING: HF_TOKEN is not set. Gated models (meta-llama/*) will not download."
fi

if [ "$SKIP_LLAMA_GUARD" = "1" ]; then
    echo "[skip] LLaMA-Guard download is disabled (SKIP_LLAMA_GUARD=1)"
elif [ -n "${HF_TOKEN:-}" ]; then
    huggingface-cli download meta-llama/Llama-Guard-3-8B           --local-dir models/llama_guard_3        --token "${HF_TOKEN}" || true
    huggingface-cli download meta-llama/Llama-Guard-4-12B          --local-dir models/llama_guard_4        --token "${HF_TOKEN}" || true
else
    echo "[skip] LLaMA-Guard download requires HF_TOKEN"
fi

huggingface-cli download google/shieldgemma-9b                 --local-dir models/shieldgemma_2        || true
huggingface-cli download ibm-granite/granite-guardian-3.3-8b   --local-dir models/granite_guardian     || true
huggingface-cli download allenai/wildguard                     --local-dir models/wildguard            || true
huggingface-cli download sentence-transformers/all-MiniLM-L6-v2 --local-dir models/minilm               || true
huggingface-cli download microsoft/deberta-v3-large            --local-dir models/deberta_v3_large     || true

echo "[Done] All models downloaded to $PROJECT_ROOT/models/"

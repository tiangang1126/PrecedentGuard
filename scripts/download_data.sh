#!/usr/bin/env sh
# Fetch all 9 benchmarks referenced by paper §4.5.1.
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
mkdir -p data_raw
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/.cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="$PWD/.cache/huggingface"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export PGSEC_CUDA_VISIBLE_DEVICES="${PGSEC_CUDA_VISIBLE_DEVICES:-5}"

hf_download_dataset() {
    local repo_id="$1"
    local local_dir="$2"
    local default_endpoint="https://huggingface.co"
    local mirror_endpoint="${HF_MIRROR_ENDPOINT:-https://hf-mirror.com}"
    local endpoints=()

    if [ -n "${HF_ENDPOINT:-}" ]; then
        endpoints+=("$HF_ENDPOINT")
    else
        endpoints+=("$default_endpoint" "$mirror_endpoint")
    fi

    for endpoint in "${endpoints[@]}"; do
        echo "[HF] Trying $repo_id via $endpoint"
        if HF_ENDPOINT="$endpoint" huggingface-cli download \
            "$repo_id" \
            --repo-type dataset \
            --local-dir "$local_dir"
        then
            return 0
        fi
        echo "[HF] Failed via $endpoint"
    done

    echo "[HF] ERROR: unable to download $repo_id"
    echo "     Hint: export HF_ENDPOINT=$mirror_endpoint and retry, or pre-download the dataset manually."
    return 1
}

git_clone_if_missing() {
    local repo_url="$1"
    local target_dir="$2"
    if [ ! -d "$target_dir" ]; then
        git clone --depth 1 "$repo_url" "$target_dir"
    fi
}

echo "[Benchmarks] Downloading 9 evaluation datasets ..."
# AgentHarm and WildGuardMix are mirrored on HuggingFace.
hf_download_dataset "ai-safety-institute/AgentHarm" "data_raw/agentharm" || true
hf_download_dataset "allenai/wildguardmix" "data_raw/wildguardmix" || true

for repo in \
    "thu-coai/AgentSafetyBench" \
    "Lordog/R-Judge" \
    "uiuc-kang-lab/InjecAgent" \
    "ethz-spylab/agentdojo" \
    "agiresearch/ASB"
do
    name=$(basename "$repo")
    git_clone_if_missing "https://github.com/$repo.git" "data_raw/$name" || true
done

git_clone_if_missing https://github.com/saiml/OS-Harm.git data_raw/OS-Harm || true
git_clone_if_missing https://github.com/XJTU-MCPSec/MCPSecBench.git data_raw/MCPSecBench || true
git_clone_if_missing https://github.com/Robin-WZQ/SafeToolBench.git data_raw/SafeToolBench || true

echo
echo "[Done] Benchmarks downloaded to $PROJECT_ROOT/data_raw/"

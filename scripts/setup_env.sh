#!/usr/bin/env bash
# Bootstrap the PrecedentGuard v2 reproducibility environment.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

ENV_PREFIX="${PGSEC_ENV_PREFIX:-/home/ltq/anaconda3/envs/pgsec}"
CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$PROJECT_ROOT/.cache/conda-pkgs}"
PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PROJECT_ROOT/.cache/pip}"
export PIP_NO_CACHE_DIR="${PIP_NO_CACHE_DIR:-1}"

mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$PROJECT_ROOT/logs"

echo "[1/4] Creating conda env '$ENV_PREFIX' (python 3.10) ..."
if ! command -v conda &>/dev/null; then
    echo "ERROR: conda not found in PATH" >&2
    exit 1
fi
if [ ! -d "$ENV_PREFIX" ]; then
    CONDA_PKGS_DIRS="$CONDA_PKGS_DIRS" conda create -y -p "$ENV_PREFIX" python=3.10
fi

echo "[2/4] Installing requirements ..."
CONDA_PKGS_DIRS="$CONDA_PKGS_DIRS" PIP_CACHE_DIR="$PIP_CACHE_DIR" conda run -p "$ENV_PREFIX" \
    pip install --upgrade pip wheel setuptools
CONDA_PKGS_DIRS="$CONDA_PKGS_DIRS" PIP_CACHE_DIR="$PIP_CACHE_DIR" PIP_PROGRESS_BAR=off conda run -p "$ENV_PREFIX" pip install \
    --index-url https://download.pytorch.org/whl/cu128 \
    --extra-index-url https://pypi.org/simple \
    -r "$PROJECT_ROOT/requirements.txt"
CONDA_PKGS_DIRS="$CONDA_PKGS_DIRS" PIP_CACHE_DIR="$PIP_CACHE_DIR" conda run -p "$ENV_PREFIX" \
    pip install -e "$PROJECT_ROOT"

echo "[3/4] Snapshotting env to configs/environment.lock.yml ..."
mkdir -p "$PROJECT_ROOT/configs"
conda env export --prefix "$ENV_PREFIX" --no-builds > "$PROJECT_ROOT/configs/environment.lock.yml"

echo "[4/4] Running sanity check ..."
CONDA_PKGS_DIRS="$CONDA_PKGS_DIRS" PIP_CACHE_DIR="$PIP_CACHE_DIR" conda run -p "$ENV_PREFIX" \
    pytest "$PROJECT_ROOT/tests" -x -q 2>&1 | tee "$PROJECT_ROOT/logs/setup_sanity.log" || true

echo
echo "Environment '$ENV_PREFIX' is ready."
echo "Activate with: conda activate $ENV_PREFIX"

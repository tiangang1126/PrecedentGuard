#!/usr/bin/env bash
# WEEK 6: Reproducibility kit packaging.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PGSEC_GPU_INDEX="${PGSEC_GPU_INDEX:-5}"
export PGSEC_GPU_BINDING="${PGSEC_GPU_BINDING:-GPU-a58b5dff-77f7-2dca-ba31-324415b10592}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${PGSEC_GPU_BINDING}}"
export PGSEC_CUDA_VISIBLE_DEVICES="${PGSEC_CUDA_VISIBLE_DEVICES:-${PGSEC_GPU_INDEX}}"

VERSION="${PGSEC_VERSION:-v1.0.0-aaai2027}"
REL="release/${VERSION}"
mkdir -p "$REL"

echo "[Week 6.1] Snapshot source code"
rsync -av --exclude=__pycache__ --exclude=.cache src/ "$REL/src/"
rsync -av configs/ "$REL/configs/"
rsync -av scripts/ "$REL/scripts/"
rsync -av tests/ "$REL/tests/"
rsync -av docs/ "$REL/docs/"
rsync -av paper/ "$REL/paper/"
cp requirements.txt LICENSE README.md CITATION.cff Dockerfile pyproject.toml "$REL/" 2>/dev/null || true

echo "[Week 6.2] Reference verification"
python scripts/verify_references.py --paper paper/PrecedentGuard_v2_OralReady.md \
    --output "$REL/reference_verification.log" || true

echo "[Week 6.3] Docker image"
docker build -t precedentguard:${VERSION} -f Dockerfile "$REL"
docker save precedentguard:${VERSION} | gzip > "$REL/precedentguard_${VERSION}.tar.gz"

echo "[Week 6.4] Tarball"
tar czf "release/precedentguard_${VERSION}.tar.gz" -C release "${VERSION}"

echo "[Week 6] Done. Release at: release/${VERSION}/"

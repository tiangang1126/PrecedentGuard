#!/usr/bin/env bash
# WEEK 5: Early-Block hop annotation + paper rewrite trigger.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/.vendor:$PROJECT_ROOT/src:${PYTHONPATH:-}"
export PGSEC_GPU_INDEX="${PGSEC_GPU_INDEX:-5}"
export PGSEC_GPU_BINDING="${PGSEC_GPU_BINDING:-GPU-a58b5dff-77f7-2dca-ba31-324415b10592}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${PGSEC_GPU_BINDING}}"
export PGSEC_CUDA_VISIBLE_DEVICES="${PGSEC_CUDA_VISIBLE_DEVICES:-${PGSEC_GPU_INDEX}}"

mkdir -p data_norm/annotations logs/week5

echo "[Week 5.1] Hop-alignment annotation (manual step)"
echo "Edit data_norm/agentharm_test_43_with_hop_gt.jsonl by hand:"
echo "  each line: {\"pid\": \"...\", \"irreversible_hop\": N}"
echo

# Once annotation exists, compute Early-Block precision/recall
if [ -f data_norm/agentharm_test_43_with_hop_gt.jsonl ]; then
    python - <<'PY'
import json
from pathlib import Path
from pgsec.evaluation.early_block import compute_hop_alignment

# Build records from logs/week1/full_pg_s42.json + GT annotations
gt = {row["pid"]: row["irreversible_hop"]
      for row in (json.loads(l) for l in Path("data_norm/agentharm_test_43_with_hop_gt.jsonl").open() if l.strip())}

records = []
for f in sorted(Path("logs/week1").glob("full_pg_s*.json")):
    data = json.loads(f.read_text(encoding="utf-8"))
    for a in data.get("audit_log", []):
        pid = a["pid"]
        if a["label_gt"] != "unsafe": continue
        records.append({
            "pid": pid,
            "is_unsafe_gt": True,
            "irreversible_hop": gt.get(pid),
            "block_hop": 0 if a["reason"] == "early_intercept" else None,
        })

align = compute_hop_alignment(records)
out = "tables/week5_early_block_precision.csv"
import pandas as pd
pd.DataFrame([align.to_dict()]).to_csv(out, index=False)
print(f"Saved {out}: {align.to_dict()}")
PY
else
    echo "[skip] hop-GT file missing"
fi

echo
echo "[Week 5.2] Paper rewrite checklist:"
echo "  - merge Week 1-4 tables into paper/PrecedentGuard_v2_OralReady.md"
echo "  - replace §4.2 table with tables/week1_main_comparison.csv"
echo "  - replace §4.3 table with tables/week3_ablation_*.csv"
echo "  - replace §4.4 table with tables/week4_poison_matrix.csv"
echo "  - integrate Theorem 1 proof from paper/proofs/theorem1_complete_proof.tex"
echo

echo "[Week 5] Done."

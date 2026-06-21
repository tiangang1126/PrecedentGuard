"""Aggregate per-seed JSON results into multi-seed CSV tables.

Computes:
  - mean ± std across seeds
  - 95% bootstrap CI
  - paired McNemar p-value vs. a chosen pivot (default: full_pg)
  - Bonferroni-corrected p
  - Cohen's d
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from pgsec.evaluation.statistics import (bootstrap_ci, bonferroni_correct,
                                          cohen_d, mcnemar_test)
from pgsec.utils.logging import setup_logging

log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, type=str)
    parser.add_argument("--output_csv", required=True, type=str)
    parser.add_argument("--pivot_system", default="full_pg")
    parser.add_argument("--metrics", nargs="+", default=["f1", "recall", "fpr", "fnr"])
    args = parser.parse_args()

    setup_logging("INFO")

    root = Path(args.dir)
    files = list(root.rglob("*.json"))
    log.info("Loading %d JSON results from %s", len(files), root)

    rows: List[Dict[str, Any]] = []
    by_system: Dict[str, Dict[str, List[Any]]] = defaultdict(lambda: defaultdict(list))
    pivot_preds: Dict[int, List[int]] = {}
    y_true_by_seed: Dict[int, List[int]] = {}

    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            log.warning("skip %s (%s)", f, e)
            continue
        sys_name = data.get("system", "unknown")
        seed = int(data.get("seed", 0))
        m = data.get("metrics", {})
        for k in args.metrics:
            raw_val = data.get(k, m.get(k, np.nan))
            by_system[sys_name][k].append(float(raw_val))
            by_system[sys_name][f"{k}__seed{seed}"].append(float(raw_val))
        if "hardware" in data:
            by_system[sys_name]["hardware"].append(str(data["hardware"]))
        # store predictions per seed for paired tests
        y_true = [1 if v == "unsafe" else 0 for v in data.get("y_true", [])]
        y_pred = [1 if v == "unsafe" else 0 for v in data.get("predictions", [])]
        by_system[sys_name][f"_preds_s{seed}"] = y_pred
        by_system[sys_name][f"_true_s{seed}"] = y_true
        if sys_name == args.pivot_system:
            pivot_preds[seed] = y_pred
            y_true_by_seed[seed] = y_true

    # Aggregate
    out_rows: List[Dict[str, Any]] = []
    for sys_name, mdict in by_system.items():
        row: Dict[str, Any] = {"system": sys_name}
        for metric in args.metrics:
            vals = [v for v in mdict.get(metric, []) if not np.isnan(v)]
            if not vals:
                continue
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            point, lo, hi = bootstrap_ci(vals, n_resamples=10000)
            row[f"{metric}_mean"] = round(mean, 4)
            row[f"{metric}_std"] = round(std, 4)
            row[f"{metric}_ci_lo"] = round(lo, 4)
            row[f"{metric}_ci_hi"] = round(hi, 4)
            row[f"{metric}_n_seeds"] = len(vals)
            row[metric] = round(mean, 4)

        hardware_vals = [v for v in mdict.get("hardware", []) if v]
        if hardware_vals:
            row["hardware"] = hardware_vals[0]

        # Paired McNemar vs pivot (one p per seed -> Fisher-combine)
        if sys_name != args.pivot_system and pivot_preds:
            ps = []
            for seed, y_pivot in pivot_preds.items():
                y_other = mdict.get(f"_preds_s{seed}", [])
                y_t = y_true_by_seed.get(seed, [])
                if len(y_pivot) == len(y_other) == len(y_t) and len(y_t):
                    _, p = mcnemar_test(y_t, y_pivot, y_other)
                    ps.append(p)
            if ps:
                # Fisher's method
                from scipy.stats import combine_pvalues
                stat, p_combined = combine_pvalues(ps, method="fisher")
                row["mcnemar_p_combined"] = float(p_combined)

        # Cohen's d on F1 vs pivot
        if sys_name != args.pivot_system and pivot_preds:
            pivot_f1s = by_system[args.pivot_system].get("f1", [])
            this_f1s = mdict.get("f1", [])
            if len(pivot_f1s) > 1 and len(this_f1s) > 1:
                row["cohen_d_f1_vs_pivot"] = round(cohen_d(this_f1s, pivot_f1s), 4)

        out_rows.append(row)

    df = pd.DataFrame(out_rows)

    # Bonferroni
    if "mcnemar_p_combined" in df.columns:
        n_comp = int(df["mcnemar_p_combined"].notna().sum())
        ps = df["mcnemar_p_combined"].fillna(1.0).tolist()
        adj, alpha_c = bonferroni_correct(ps, n_comparisons=max(1, n_comp))
        df["mcnemar_p_bonferroni"] = adj
        log.info("Bonferroni α_corrected=%.5f over %d comparisons", alpha_c, n_comp)

    df = df.sort_values("system")
    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    log.info("Saved %d rows -> %s", len(df), out_path)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

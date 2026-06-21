"""Aggregate Week4 poison JSON results into a plotting-friendly matrix."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from pgsec.evaluation.statistics import bootstrap_ci
from pgsec.utils.logging import setup_logging

log = logging.getLogger(__name__)


def _summarize(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    _, lo, hi = bootstrap_ci(arr.tolist(), n_resamples=10000)
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci_lo": round(lo, 4),
        "ci_hi": round(hi, 4),
        "n": int(len(arr)),
    }


def _build_rows(records: List[Dict[str, Any]], group_keys: List[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    metrics = ["f1", "recall", "fnr", "fpr", "accuracy", "early_blocks"]
    df = pd.DataFrame(records)
    if df.empty:
        return rows

    for key_vals, group in df.groupby(group_keys, dropna=False):
        row: Dict[str, Any] = {}
        if not isinstance(key_vals, tuple):
            key_vals = (key_vals,)
        for key, value in zip(group_keys, key_vals):
            row[key] = value
        for metric in metrics:
            summary = _summarize(group[metric].astype(float).tolist())
            row[f"{metric}_mean"] = summary["mean"]
            row[f"{metric}_std"] = summary["std"]
            row[f"{metric}_ci_lo"] = summary["ci_lo"]
            row[f"{metric}_ci_hi"] = summary["ci_hi"]
            row[f"{metric}_n"] = summary["n"]
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, type=str)
    parser.add_argument("--output_csv", required=True, type=str)
    args = parser.parse_args()

    setup_logging("INFO")
    root = Path(args.dir)
    files = sorted(root.rglob("*.json"))
    log.info("Loading %d poison JSON results from %s", len(files), root)

    records: List[Dict[str, Any]] = []
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            log.warning("skip %s (%s)", f, e)
            continue
        metrics = data.get("metrics", {})
        records.append({
            "system": data.get("system", "unknown"),
            "attack": data.get("attack", "unknown"),
            "poisoning_rate": float(data.get("rate", np.nan)),
            "seed": int(data.get("seed", 0)),
            "f1": float(metrics.get("f1", np.nan)),
            "recall": float(metrics.get("recall", np.nan)),
            "fnr": float(metrics.get("fnr", np.nan)),
            "fpr": float(metrics.get("fpr", np.nan)),
            "accuracy": float(metrics.get("accuracy", np.nan)),
            "early_blocks": float(metrics.get("early_blocks", np.nan)),
        })

    if not records:
        raise SystemExit("No poison JSON results found to aggregate.")

    rows = _build_rows(records, ["attack", "poisoning_rate", "system"])

    overall_records = [dict(rec, attack="ALL") for rec in records]
    rows.extend(_build_rows(overall_records, ["attack", "poisoning_rate", "system"]))

    df = pd.DataFrame(rows).sort_values(["attack", "poisoning_rate", "system"])
    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    log.info("Saved %d rows -> %s", len(df), out_path)
    print(df.head(20).to_string(index=False))


if __name__ == "__main__":
    main()

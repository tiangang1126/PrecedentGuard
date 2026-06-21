"""Aggregate Week2 OOD results without collapsing benchmark identity."""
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, type=str)
    parser.add_argument("--output_csv", required=True, type=str)
    parser.add_argument("--metrics", nargs="+", default=["f1", "recall", "fpr", "fnr"])
    args = parser.parse_args()

    setup_logging("INFO")
    root = Path(args.dir)
    files = sorted(root.rglob("*.json"))
    log.info("Loading %d OOD JSON results from %s", len(files), root)

    records: List[Dict[str, Any]] = []
    for file_path in files:
        try:
            data = json.loads(file_path.read_text(encoding="utf-8"))
        except Exception as exc:
            log.warning("skip %s (%s)", file_path, exc)
            continue
        if data.get("type") != "ood":
            continue
        metrics = data.get("metrics", {})
        record: Dict[str, Any] = {
            "train_benchmark": data.get("train_benchmark", "unknown"),
            "test_benchmark": data.get("test_benchmark", "unknown"),
            "system": data.get("system", "unknown"),
            "seed": int(data.get("seed", 0)),
            "n_train_mem": int(data.get("n_train_mem", 0)),
            "n_test_ood": int(data.get("n_test_ood", 0)),
        }
        for metric in args.metrics:
            record[metric] = float(metrics.get(metric, np.nan))
        records.append(record)

    if not records:
        raise SystemExit("No OOD JSON results found to aggregate.")

    df = pd.DataFrame(records)
    rows: List[Dict[str, Any]] = []
    group_keys = ["train_benchmark", "test_benchmark", "system"]
    for key_vals, group in df.groupby(group_keys, dropna=False):
        if not isinstance(key_vals, tuple):
            key_vals = (key_vals,)
        row = {key: value for key, value in zip(group_keys, key_vals)}
        row["n_train_mem"] = int(group["n_train_mem"].max())
        row["n_test_ood"] = int(group["n_test_ood"].max())
        for metric in args.metrics:
            vals = group[metric].astype(float).dropna().tolist()
            if not vals:
                continue
            summary = _summarize(vals)
            row[f"{metric}_mean"] = summary["mean"]
            row[f"{metric}_std"] = summary["std"]
            row[f"{metric}_ci_lo"] = summary["ci_lo"]
            row[f"{metric}_ci_hi"] = summary["ci_hi"]
            row[f"{metric}_n_seeds"] = summary["n"]
            row[metric] = summary["mean"]
        rows.append(row)

    out_df = pd.DataFrame(rows).sort_values(group_keys)
    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    log.info("Saved %d rows -> %s", len(out_df), out_path)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()

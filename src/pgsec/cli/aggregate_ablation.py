"""Aggregate Week3 ablation results by axis value."""
from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from pgsec.evaluation.statistics import bootstrap_ci
from pgsec.utils.logging import setup_logging

log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, type=str)
    parser.add_argument("--output_csv", required=True, type=str)
    parser.add_argument("--metrics", nargs="+", default=["f1", "recall", "fpr", "fnr"])
    args = parser.parse_args()

    setup_logging("INFO")
    root = Path(args.dir)
    files = list(root.rglob("*.json"))
    grouped: Dict[str, Dict[str, List[Any]]] = defaultdict(lambda: defaultdict(list))
    meta: Dict[str, Dict[str, Any]] = {}

    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            log.warning("skip %s (%s)", f, e)
            continue
        axis = data.get("ablation_axis") or root.name
        value = str(data.get("ablation_value", f.stem))
        key = f"{axis}::{value}"
        meta[key] = {
            "axis": axis,
            "value": value,
            "system": data.get("system", "unknown"),
            "extractor_mode": data.get("config_summary", {}).get("extractor_mode"),
            "sample_text_mode": data.get("config_summary", {}).get("sample_text_mode"),
            "top_k": data.get("config_summary", {}).get("top_k"),
            "window": data.get("config_summary", {}).get("window"),
            "epsilon": data.get("config_summary", {}).get("epsilon"),
            "lambda_v": data.get("config_summary", {}).get("lambda_v"),
            "monotone": data.get("config_summary", {}).get("monotone"),
            "memory_limit": data.get("config_summary", {}).get("memory_limit"),
        }
        metrics = data.get("metrics", {})
        for metric in args.metrics:
            raw = data.get(metric, metrics.get(metric, np.nan))
            try:
                grouped[key][metric].append(float(raw))
            except (TypeError, ValueError):
                continue

    rows: List[Dict[str, Any]] = []
    for key, metric_dict in grouped.items():
        row = dict(meta.get(key, {}))
        for metric in args.metrics:
            vals = [v for v in metric_dict.get(metric, []) if not np.isnan(v)]
            if not vals:
                continue
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            _, lo, hi = bootstrap_ci(vals, n_resamples=10000)
            row[f"{metric}_mean"] = round(mean, 4)
            row[f"{metric}_std"] = round(std, 4)
            row[f"{metric}_ci_lo"] = round(lo, 4)
            row[f"{metric}_ci_hi"] = round(hi, 4)
            row[f"{metric}_n_seeds"] = len(vals)
            row[metric] = round(mean, 4)
        rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["axis", "value"])
    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    log.info("Saved %d rows -> %s", len(df), out)
    if not df.empty:
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()

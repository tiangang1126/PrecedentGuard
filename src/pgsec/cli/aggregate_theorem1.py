"""Aggregate Week3 Theorem 1 validation results by poisoning rate."""
from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from pgsec.evaluation.statistics import bootstrap_ci
from pgsec.utils.logging import setup_logging

log = logging.getLogger(__name__)
RATE_RE = re.compile(r"poison_label_p(?P<rate>[0-9p]+)_s\d+\.json$")


def _decode_rate(token: str) -> float:
    return float(token.replace("p", "."))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, type=str)
    parser.add_argument("--output_csv", required=True, type=str)
    parser.add_argument("--metrics", nargs="+", default=["f1", "recall", "fpr", "fnr"])
    args = parser.parse_args()

    setup_logging("INFO")
    grouped: Dict[float, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for f in Path(args.dir).glob("*.json"):
        m = RATE_RE.match(f.name)
        if not m:
            continue
        rate = _decode_rate(m.group("rate"))
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            log.warning("skip %s (%s)", f, e)
            continue
        metric_payload = data.get("metrics", {})
        for metric in args.metrics:
            raw = data.get(metric, metric_payload.get(metric, np.nan))
            try:
                grouped[rate][metric].append(float(raw))
            except (TypeError, ValueError):
                continue

    rows: List[Dict[str, Any]] = []
    for rate, mdict in grouped.items():
        row: Dict[str, Any] = {"poisoning_rate": rate}
        for metric in args.metrics:
            vals = [v for v in mdict.get(metric, []) if not np.isnan(v)]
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
        df = df.sort_values("poisoning_rate")
    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    log.info("Saved %d rows -> %s", len(df), out)
    if not df.empty:
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()

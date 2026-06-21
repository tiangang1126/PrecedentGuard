"""Aggregate Week4 obfuscation results by extractor."""
from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from pgsec.evaluation.statistics import bootstrap_ci
from pgsec.utils.logging import setup_logging

log = logging.getLogger(__name__)

FILENAME_RE = re.compile(r"^(rule|llm|hybrid)_s(?P<seed>\d+)\.json$")


def _infer_runtime_mode(extractor: str, stderr_log: Path) -> str:
    if extractor == "rule":
        return "rule_only"
    if not stderr_log.exists():
        return "unknown"
    text = stderr_log.read_text(encoding="utf-8", errors="ignore")
    if "falling back to offline mode" in text:
        return "offline_fallback"
    return "online"


def _round_row(row: Dict[str, Any]) -> Dict[str, Any]:
    rounded: Dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, float):
            rounded[key] = round(value, 4)
        else:
            rounded[key] = value
    return rounded


def _collect_rows(root: Path, metrics: List[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    per_run_rows: List[Dict[str, Any]] = []
    grouped: Dict[str, Dict[str, List[float]]] = {}
    runtime_modes: Dict[str, set[str]] = {}

    for json_file in sorted(root.glob("*.json")):
        m = FILENAME_RE.match(json_file.name)
        if not m:
            continue
        extractor = m.group(1)
        seed = int(m.group("seed"))
        payload = json.loads(json_file.read_text(encoding="utf-8"))
        metric_payload = payload.get("metrics", {})
        stderr_log = json_file.with_suffix(".stderr.log")
        runtime_mode = _infer_runtime_mode(extractor, stderr_log)

        row: Dict[str, Any] = {
            "extractor": extractor,
            "seed": seed,
            "system": payload.get("system", "unknown"),
            "benchmark": payload.get("benchmark", "unknown"),
            "runtime_mode": runtime_mode,
            "json_path": str(json_file),
            "stderr_log": str(stderr_log),
            "n_train": payload.get("n_train"),
            "n_dev": payload.get("n_dev"),
            "n_test": payload.get("n_test"),
        }
        grouped.setdefault(extractor, {})
        runtime_modes.setdefault(extractor, set()).add(runtime_mode)

        for metric in metrics:
            raw_val = payload.get(metric, metric_payload.get(metric, np.nan))
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                val = np.nan
            row[metric] = val
            grouped[extractor].setdefault(metric, []).append(val)
        per_run_rows.append(_round_row(row))

    summary_rows: List[Dict[str, Any]] = []
    for extractor, mdict in grouped.items():
        row = {
            "extractor": extractor,
            "runtime_mode": "|".join(sorted(runtime_modes.get(extractor, {"unknown"}))),
        }
        for metric in metrics:
            vals = [v for v in mdict.get(metric, []) if not np.isnan(v)]
            if not vals:
                continue
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            _, lo, hi = bootstrap_ci(vals, n_resamples=10000)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci_lo"] = lo
            row[f"{metric}_ci_hi"] = hi
            row[f"{metric}_n_seeds"] = len(vals)
            row[metric] = mean
        summary_rows.append(_round_row(row))

    return per_run_rows, summary_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, type=str)
    parser.add_argument("--output_csv", required=True, type=str)
    parser.add_argument("--output_runs_csv", required=False, type=str)
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["f1", "recall", "fpr", "fnr", "latency_p50_ms", "latency_p95_ms"],
    )
    args = parser.parse_args()

    setup_logging("INFO")
    root = Path(args.dir)
    run_rows, summary_rows = _collect_rows(root, args.metrics)

    runs_df = pd.DataFrame(run_rows).sort_values(["extractor", "seed"])
    summary_df = pd.DataFrame(summary_rows).sort_values("extractor")

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_csv, index=False)
    log.info("Saved %d rows -> %s", len(summary_df), output_csv)
    print(summary_df.to_string(index=False))

    if args.output_runs_csv:
        runs_csv = Path(args.output_runs_csv)
        runs_csv.parent.mkdir(parents=True, exist_ok=True)
        runs_df.to_csv(runs_csv, index=False)
        log.info("Saved %d rows -> %s", len(runs_df), runs_csv)


if __name__ == "__main__":
    main()

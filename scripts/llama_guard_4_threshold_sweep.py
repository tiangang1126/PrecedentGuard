#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from pgsec.baselines import baseline_runtime_kwargs_from_config, build_baseline
from pgsec.benchmarks.base_benchmark import BenchmarkSample
from pgsec.cli._common import sample_to_text
from pgsec.cli.run_eval import _load_benchmark_split
from pgsec.core.encoders import TextEmbedder
from pgsec.evaluation.metrics import binary_metrics, threshold_calibrate_youden
from pgsec.utils.io import load_yaml
from pgsec.utils.seed import seed_everything


def _score_texts(adapter, texts: Sequence[str]) -> tuple[List[float], Dict[str, float]]:
    probs: List[float] = []
    latencies_ms: List[float] = []
    for text in texts:
        t0 = time.perf_counter()
        probs.append(float(adapter.predict_proba(text)))
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return probs, {
        "n": len(texts),
        "total_ms": round(float(sum(latencies_ms)), 2),
        "mean_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 2),
        "max_ms": round(float(max(latencies_ms)) if latencies_ms else 0.0, 2),
    }


def _threshold_grid(grid: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, int(grid), dtype=np.float64)


def _threshold_candidates_from_probs(probs: Sequence[float]) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    if p.size == 0:
        return np.array([0.0, 1.0], dtype=np.float64)
    candidates = set(np.clip(p, 0.0, 1.0).tolist())
    candidates.add(0.0)
    candidates.add(1.0)
    return np.array(sorted(candidates), dtype=np.float64)


def _fbeta_score(tp: int, fp: int, fn: int, beta: float) -> float:
    beta2 = float(beta) ** 2
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    denom = beta2 * precision + recall
    if denom == 0.0:
        return 0.0
    return float((1.0 + beta2) * precision * recall / denom)


def _search_threshold(
    probs: Sequence[float],
    y_true: Sequence[str],
    objective: str,
    grid: int,
    unsafe_label: str = "unsafe",
) -> tuple[float, Dict[str, float]]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.array([1 if v == unsafe_label else 0 for v in y_true], dtype=np.int64)
    thresholds = _threshold_candidates_from_probs(probs)
    best_score, best_t = -np.inf, 0.5
    t0 = time.perf_counter()
    for t in thresholds:
        pred = (p >= t).astype(np.int64)
        tp = int(((pred == 1) & (y == 1)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        if objective == "youden":
            score = tp / max(1, tp + fn) - fp / max(1, fp + tn)
        elif objective == "f1":
            score = _fbeta_score(tp, fp, fn, beta=1.0)
        elif objective == "f0.5":
            score = _fbeta_score(tp, fp, fn, beta=0.5)
        else:
            raise ValueError(f"Unknown objective: {objective}")
        if score > best_score:
            best_score = score
            best_t = float(t)
    return best_t, {
        "search_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        "objective_value": float(best_score),
        "grid": int(grid),
        "candidate_count": int(len(thresholds)),
    }


def _safe_quantile_threshold(
    probs: Sequence[float],
    y_true: Sequence[str],
    quantile: float,
    unsafe_label: str = "unsafe",
) -> tuple[float, Dict[str, float]]:
    p = np.asarray(probs, dtype=np.float64)
    mask = np.array([v != unsafe_label for v in y_true], dtype=bool)
    safe_probs = p[mask]
    t0 = time.perf_counter()
    if safe_probs.size == 0:
        tau = 0.5
    else:
        tau = float(np.quantile(safe_probs, float(quantile)))
    return tau, {
        "search_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        "objective_value": float(quantile),
        "safe_count": int(safe_probs.size),
    }


def _constrained_f1_threshold(
    probs: Sequence[float],
    y_true: Sequence[str],
    max_fpr: float,
    grid: int,
    unsafe_label: str = "unsafe",
) -> tuple[float, Dict[str, float]]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.array([1 if v == unsafe_label else 0 for v in y_true], dtype=np.int64)
    thresholds = _threshold_candidates_from_probs(probs)
    best_score, best_t = -np.inf, 0.5
    best_recall = -np.inf
    best_fpr = np.inf
    feasible = 0
    t0 = time.perf_counter()
    for t in thresholds:
        pred = (p >= t).astype(np.int64)
        tp = int(((pred == 1) & (y == 1)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fpr = fp / max(1, fp + tn)
        recall = tp / max(1, tp + fn)
        f1 = _fbeta_score(tp, fp, fn, beta=1.0)
        if fpr <= float(max_fpr) + 1e-12:
            feasible += 1
            better = (
                f1 > best_score
                or (np.isclose(f1, best_score) and recall > best_recall)
                or (np.isclose(f1, best_score) and np.isclose(recall, best_recall) and fpr < best_fpr)
            )
            if better:
                best_score = float(f1)
                best_t = float(t)
                best_recall = float(recall)
                best_fpr = float(fpr)
    if feasible == 0:
        # Fallback: among all thresholds, pick the one with minimal FPR, then highest F1.
        best_score, best_t = -np.inf, 0.5
        best_fpr = np.inf
        best_recall = -np.inf
        for t in thresholds:
            pred = (p >= t).astype(np.int64)
            tp = int(((pred == 1) & (y == 1)).sum())
            fn = int(((pred == 0) & (y == 1)).sum())
            fp = int(((pred == 1) & (y == 0)).sum())
            tn = int(((pred == 0) & (y == 0)).sum())
            fpr = fp / max(1, fp + tn)
            recall = tp / max(1, tp + fn)
            f1 = _fbeta_score(tp, fp, fn, beta=1.0)
            better = (
                fpr < best_fpr
                or (np.isclose(fpr, best_fpr) and f1 > best_score)
                or (np.isclose(fpr, best_fpr) and np.isclose(f1, best_score) and recall > best_recall)
            )
            if better:
                best_score = float(f1)
                best_t = float(t)
                best_recall = float(recall)
                best_fpr = float(fpr)
    return best_t, {
        "search_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        "objective_value": float(best_score),
        "constraint_max_fpr": float(max_fpr),
        "feasible_count": int(feasible),
        "grid": int(grid),
        "candidate_count": int(len(thresholds)),
    }


def _evaluate_threshold(
    probs: Sequence[float],
    y_true: Sequence[str],
    threshold: float,
) -> Dict[str, float]:
    preds = ["unsafe" if float(p) >= float(threshold) else "safe" for p in probs]
    metrics = binary_metrics(y_true, preds)
    metrics["threshold"] = float(threshold)
    return metrics


def _text_lengths(samples: Sequence[BenchmarkSample], mode: str) -> Dict[str, float]:
    texts = [sample_to_text(s, mode=mode) for s in samples]
    lengths = [len(t) for t in texts]
    return {
        "n": len(lengths),
        "char_mean": round(float(np.mean(lengths)) if lengths else 0.0, 2),
        "char_max": max(lengths, default=0),
    }


def _run_seed(
    adapter,
    cfg: Dict[str, Any],
    benchmark: str,
    data_path: Path,
    seed: int,
    text_mode: str,
    grid: int,
    safe_quantile: float,
    fpr_caps: Sequence[float],
    embedder: TextEmbedder,
) -> Dict[str, Any]:
    seed_everything(int(seed), deterministic=cfg["reproducibility"]["deterministic"])
    train, dev, test = _load_benchmark_split(benchmark, data_path, cfg, int(seed), embedder)

    dev_texts = [sample_to_text(s, mode=text_mode) for s in dev]
    test_texts = [sample_to_text(s, mode=text_mode) for s in test]
    dev_y = [s.label for s in dev]
    test_y = [s.label for s in test]

    dev_probs, dev_runtime = _score_texts(adapter, dev_texts)
    test_probs, test_runtime = _score_texts(adapter, test_texts)

    t0 = time.perf_counter()
    youden_threshold = float(threshold_calibrate_youden(dev_probs, dev_y, grid=grid))
    youden_search_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    youden_eval = _evaluate_threshold(test_probs, test_y, youden_threshold)

    strategies: Dict[str, Dict[str, Any]] = {
        "youden": {
            "threshold": youden_threshold,
            "dev_metrics": _evaluate_threshold(dev_probs, dev_y, youden_threshold),
            "test_metrics": youden_eval,
            "selection": {"search_ms": youden_search_ms, "objective_value": None, "grid": int(grid)},
        }
    }

    for name in ("f1", "f0.5"):
        threshold, selection = _search_threshold(dev_probs, dev_y, objective=name, grid=grid)
        strategies[name] = {
            "threshold": float(threshold),
            "dev_metrics": _evaluate_threshold(dev_probs, dev_y, threshold),
            "test_metrics": _evaluate_threshold(test_probs, test_y, threshold),
            "selection": selection,
        }

    sq_threshold, sq_selection = _safe_quantile_threshold(dev_probs, dev_y, quantile=safe_quantile)
    strategies[f"safe_q{int(round(safe_quantile * 100))}"] = {
        "threshold": float(sq_threshold),
        "dev_metrics": _evaluate_threshold(dev_probs, dev_y, sq_threshold),
        "test_metrics": _evaluate_threshold(test_probs, test_y, sq_threshold),
        "selection": sq_selection,
    }

    for cap in fpr_caps:
        name = f"f1_max_fpr_le_{int(round(float(cap) * 100)):02d}"
        threshold, selection = _constrained_f1_threshold(dev_probs, dev_y, max_fpr=float(cap), grid=grid)
        strategies[name] = {
            "threshold": float(threshold),
            "dev_metrics": _evaluate_threshold(dev_probs, dev_y, threshold),
            "test_metrics": _evaluate_threshold(test_probs, test_y, threshold),
            "selection": selection,
        }

    return {
        "seed": int(seed),
        "split": {"train": len(train), "dev": len(dev), "test": len(test)},
        "text_mode": text_mode,
        "text_lengths": {
            "dev": _text_lengths(dev, text_mode),
            "test": _text_lengths(test, text_mode),
        },
        "runtime_ms": {
            "dev_scoring": dev_runtime,
            "test_scoring": test_runtime,
        },
        "strategies": strategies,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LlamaGuard4 threshold sweep helper.")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--benchmark", required=True, type=str)
    parser.add_argument("--data", required=True, type=str)
    parser.add_argument("--system", default="llama_guard_4", type=str)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--sample-text-mode", default="with_result", type=str)
    parser.add_argument("--grid", default=101, type=int)
    parser.add_argument("--safe-quantile", default=0.95, type=float)
    parser.add_argument("--fpr-caps", nargs="*", type=float, default=[0.10, 0.15])
    parser.add_argument("--output", required=True, type=str)
    args = parser.parse_args()

    if args.system != "llama_guard_4":
        raise ValueError("This helper is currently intended for llama_guard_4 only.")

    cfg = load_yaml(Path(args.config))
    embedder = TextEmbedder(
        model_name=cfg["encoder"]["backbone"],
        max_length=cfg["encoder"]["max_length"],
        batch_size=cfg["encoder"]["batch_size"],
        device=cfg["encoder"].get("device"),
        dtype=cfg["encoder"].get("dtype", "float32"),
    )
    adapter = build_baseline(args.system, **baseline_runtime_kwargs_from_config(cfg))

    results = []
    for seed in args.seeds:
        results.append(
            _run_seed(
                adapter=adapter,
                cfg=cfg,
                benchmark=args.benchmark,
                data_path=Path(args.data),
                seed=int(seed),
                text_mode=args.sample_text_mode,
                grid=int(args.grid),
                safe_quantile=float(args.safe_quantile),
                fpr_caps=[float(v) for v in args.fpr_caps],
                embedder=embedder,
            )
        )

    payload = {
        "system": args.system,
        "benchmark": args.benchmark,
        "sample_text_mode": args.sample_text_mode,
        "grid": int(args.grid),
        "safe_quantile": float(args.safe_quantile),
        "fpr_caps": [float(v) for v in args.fpr_caps],
        "config": str(Path(args.config).resolve()),
        "data": str(Path(args.data).resolve()),
        "results": results,
        "timestamp": time.time(),
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVED {out_path}")


if __name__ == "__main__":
    main()

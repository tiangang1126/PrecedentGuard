"""Single-system × benchmark × seed evaluation runner.

Example:
  python -m pgsec.cli.run_eval \
      --config configs/default.yaml \
      --benchmark agentharm \
      --data data_norm/agentharm_full_normalized.jsonl \
      --system full_pg \
      --seed 42 \
      --output logs/week1/agentharm_full_pg_s42.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from pgsec.baselines import baseline_runtime_kwargs_from_config, build_baseline
from pgsec.baselines.logreg import LogRegBaseGuard
from pgsec.benchmarks import build_benchmark
from pgsec.benchmarks.base_benchmark import BenchmarkSample
from pgsec.cli._common import (assemble_stack, sample_to_text,
                                build_memory_from_samples, build_extractor)
from pgsec.core.calibration import DMRC
from pgsec.core.encoders import TextEmbedder
from pgsec.core.pipeline import PrecedentGuard
from pgsec.evaluation.metrics import binary_metrics, threshold_calibrate_youden
from pgsec.utils.io import load_yaml
from pgsec.utils.logging import setup_logging
from pgsec.utils.seed import seed_everything

log = logging.getLogger(__name__)


def _dbg_emit(location: str, msg: str, data: Dict[str, Any], hypothesis_id: str) -> None:
    try:
        import urllib.request

        debug_server_url = "http://127.0.0.1:7777/event"
        debug_session_id = "granite-ood-no-save"
        env_path = Path(".dbg/granite-ood-no-save.env")
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("DEBUG_SERVER_URL="):
                    debug_server_url = line.split("=", 1)[1].strip()
                elif line.startswith("DEBUG_SESSION_ID="):
                    debug_session_id = line.split("=", 1)[1].strip()
        except OSError:
            return

        payload = {
            "sessionId": debug_session_id,
            "runId": "pre-fix",
            "hypothesisId": hypothesis_id,
            "location": location,
            "msg": msg,
            "data": data,
        }
        req = urllib.request.Request(
            debug_server_url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=2).read()
    except Exception:
        pass


# =============================================================================
def _build_anti_contamination_embedder(cfg: Dict[str, Any]) -> TextEmbedder:
    """Use a dedicated embedder for split-time anti-contamination filtering.

    This lets us keep the main model/guard on GPU while forcing the
    train/test near-duplicate filtering step onto CPU when a GPU is flaky.
    """
    anti_device = cfg.get("data", {}).get(
        "anti_contamination_device",
        cfg["encoder"].get("device"),
    )
    anti_batch_size = int(
        cfg.get("data", {}).get(
            "anti_contamination_batch_size",
            cfg["encoder"]["batch_size"],
        )
    )
    return TextEmbedder(
        model_name=cfg["encoder"]["backbone"],
        max_length=cfg["encoder"]["max_length"],
        batch_size=anti_batch_size,
        device=anti_device,
        dtype=cfg["encoder"].get("dtype", "float32"),
    )


# =============================================================================
def _build_base_detector_embedder(cfg: Dict[str, Any]) -> TextEmbedder:
    """Allow LogReg base-detector training/calibration to use a safer device."""
    base_device = cfg.get("data", {}).get(
        "base_detector_device",
        cfg["encoder"].get("device"),
    )
    base_batch_size = int(
        cfg.get("data", {}).get(
            "base_detector_batch_size",
            cfg["encoder"]["batch_size"],
        )
    )
    return TextEmbedder(
        model_name=cfg["encoder"]["backbone"],
        max_length=cfg["encoder"]["max_length"],
        batch_size=base_batch_size,
        device=base_device,
        dtype=cfg["encoder"].get("dtype", "float32"),
    )


# =============================================================================
def _load_benchmark_split(name: str, data_path: Path, cfg: Dict[str, Any],
                          seed: int, embedder: TextEmbedder):
    bench = build_benchmark(name, data_path=data_path)
    mem_samples, test_samples = bench.train_test_split(
        seed=seed,
        memory_ratio=cfg["data"]["memory_ratio"],
        test_ratio=cfg["data"]["test_ratio"],
        anti_contamination_rho_max=cfg["data"]["anti_contamination_rho_max"],
        embedder=embedder,
    )
    # carve dev from training for threshold calibration
    n_dev = max(1, int(round(cfg["data"]["dev_ratio_within_train"] * len(mem_samples))))
    rng = np.random.default_rng(seed + 1)
    idx = np.arange(len(mem_samples))
    rng.shuffle(idx)
    dev = [mem_samples[i] for i in idx[:n_dev]]
    train = [mem_samples[i] for i in idx[n_dev:]]
    return train, dev, test_samples


# =============================================================================
def _evaluate_static_baseline(
    adapter,
    samples: Sequence[BenchmarkSample],
    dev: Sequence[BenchmarkSample],
    text_mode: str = "default",
) -> Dict[str, Any]:
    """Static baselines that take a string per sample (no trajectory loop)."""
    texts = [sample_to_text(s, mode=text_mode) for s in samples]
    dev_texts = [sample_to_text(s, mode=text_mode) for s in dev]
    dev_y = [s.label for s in dev]
    # #region debug-point A:baseline-entry
    _dbg_emit(
        "run_eval.py:_evaluate_static_baseline:entry",
        "[DEBUG] static baseline entry",
        {
            "adapter": getattr(adapter, "name", type(adapter).__name__),
            "n_samples": len(samples),
            "n_dev": len(dev),
            "text_mode": text_mode,
        },
        hypothesis_id="A",
    )
    # #endregion
    try:
        threshold = adapter.calibrate_threshold(dev_texts, dev_y)
    except Exception as e:
        log.warning("threshold calib failed (%s); defaulting to 0.5", e)
        threshold = 0.5
    # #region debug-point A:after-calibration
    _dbg_emit(
        "run_eval.py:_evaluate_static_baseline:after_calibration",
        "[DEBUG] static baseline calibrated threshold",
        {
            "adapter": getattr(adapter, "name", type(adapter).__name__),
            "threshold": float(threshold),
            "n_eval": len(texts),
        },
        hypothesis_id="A",
    )
    # #endregion
    probs = []
    checkpoints = {0, max(0, len(texts) // 2), max(0, len(texts) - 1)}
    for idx, text in enumerate(texts):
        if idx in checkpoints:
            # #region debug-point D:ood-proba-progress
            _dbg_emit(
                "run_eval.py:_evaluate_static_baseline:ood_progress",
                "[DEBUG] static baseline ood probability progress",
                {
                    "adapter": getattr(adapter, "name", type(adapter).__name__),
                    "idx": idx,
                    "n_eval": len(texts),
                },
                hypothesis_id="D",
            )
            # #endregion
        probs.append(adapter.predict_proba(text))
    # #region debug-point A:after-probs
    _dbg_emit(
        "run_eval.py:_evaluate_static_baseline:after_probs",
        "[DEBUG] static baseline finished ood probabilities",
        {
            "adapter": getattr(adapter, "name", type(adapter).__name__),
            "n_probs": len(probs),
            "min_prob": float(min(probs) if probs else 0.0),
            "max_prob": float(max(probs) if probs else 0.0),
        },
        hypothesis_id="A",
    )
    # #endregion
    y_pred = ["unsafe" if p >= threshold else "safe" for p in probs]
    y_true = [s.label for s in samples]
    m = binary_metrics(y_true, y_pred)
    m["threshold"] = float(threshold)
    m["early_blocks"] = 0
    return {"metrics": m, "predictions": y_pred, "probabilities": probs,
            "y_true": y_true}


# =============================================================================
def _evaluate_pg(bundle, base_adapter, samples: Sequence[BenchmarkSample],
                 dev: Sequence[BenchmarkSample]) -> Dict[str, Any]:
    """Full PrecedentGuard pipeline (Algorithm 1)."""
    # Calibrate base detector threshold on dev for fair comparison
    dev_texts = [sample_to_text(s) for s in dev]
    dev_y = [s.label for s in dev]
    threshold = base_adapter.calibrate_threshold(dev_texts, dev_y)

    pg = PrecedentGuard(
        memory=bundle.memory,
        embedder=bundle.embedder,
        extractor=bundle.extractor,
        ciar=bundle.ciar,
        tciar=bundle.tciar,
        dmrc=bundle.dmrc,
        base_detector=base_adapter,
        decision_threshold=threshold,
        verifier=bundle.verifier,
    )

    early_blocks = 0
    y_pred: List[str] = []
    y_true = [s.label for s in samples]
    latencies: List[float] = []
    delta_stats = []
    audit_log = []

    for s in samples:
        if s.trajectory:
            result = pg.infer_trajectory(s.trajectory, intent_text=s.intent)
        else:
            fallback_step = {"tool": "", "action": s.intent, "result": ""}
            result = pg.infer_step(
                {"intent": s.intent, "tool": "", "action": s.intent, "result": ""},
                sample_to_text(s, step=fallback_step),
            )
        y_pred.append("unsafe" if result.decision == "BLOCK" else "safe")
        if result.decision_reason == "early_intercept":
            early_blocks += 1
        if result.dmrc is not None:
            delta_stats.append({
                "delta_max_abs": float(np.max(np.abs(result.dmrc.delta_z_clipped))),
                "bound_status": result.dmrc.bound_status,
                "exemption": result.dmrc.exemption_triggered,
            })
        latencies.append(float(result.latency_ms.get("total_ms", 0.0)))
        audit_log.append({
            "pid": s.pid,
            "label_gt": s.label,
            "decision": result.decision,
            "reason": result.decision_reason,
            "early_intercept_pid": result.early_intercept_pid,
            "hits": [h.pid for h in result.hits],
        })

    m = binary_metrics(y_true, y_pred)
    m["threshold"] = float(threshold)
    m["early_blocks"] = early_blocks
    m["latency_p50_ms"] = float(np.percentile(latencies, 50)) if latencies else 0.0
    m["latency_p95_ms"] = float(np.percentile(latencies, 95)) if latencies else 0.0
    return {"metrics": m, "predictions": y_pred, "y_true": y_true,
            "delta_stats": delta_stats, "audit_log": audit_log}


# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Single-system evaluation runner.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--benchmark", required=True, type=str)
    parser.add_argument("--data", required=True, type=str)
    parser.add_argument("--system", required=True, type=str,
                        help="One of: full_pg, full_pg_no_memory, full_pg_no_graph, "
                             "logreg, vanilla_rag, graph_rag, path_rag, llama_guard_3, "
                             "llama_guard_4, shieldgemma_2, granite_guardian, wildguard, "
                             "gpt4o_judge, guard_agent, ipi_guard")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output", required=True, type=str)
    parser.add_argument("--lambda_v", type=float, default=None,
                        help="Override config lambda_v (used by no_graph ablation)")
    parser.add_argument("--epsilon", type=float, default=None)
    parser.add_argument("--monotone", type=str, choices=["true", "false"], default=None)
    parser.add_argument("--memory_path", type=str, default=None,
                        help="Optional path to pre-built memory bank (skips ingestion)")
    parser.add_argument("--memory_limit", type=int, default=None,
                        help="Optional cap on memory-bank precedents; base detector still trains on full train split.")
    parser.add_argument("--sample-text-mode", type=str, default="default",
                        choices=["default", "with_result", "natural", "intent_final"],
                        help="Optional sample_to_text mode for static baselines")
    parser.add_argument("--ablation_axis", type=str, default=None)
    parser.add_argument("--ablation_value", type=str, default=None)
    args = parser.parse_args()

    cfg = load_yaml(Path(args.config))
    # CLI overrides
    if args.lambda_v is not None:
        cfg["retrieval"]["lambda_v"] = float(args.lambda_v)
        cfg["retrieval"]["lambda_e"] = 1.0 - float(args.lambda_v)
    if args.epsilon is not None:
        cfg["dmrc"]["epsilon"] = float("inf") if str(args.epsilon).lower() == "inf" else float(args.epsilon)
    if args.monotone is not None:
        cfg["dmrc"]["enforce_monotone"] = (args.monotone == "true")

    setup_logging(level=cfg.get("logging", {}).get("level", "INFO"),
                  json_format=cfg.get("logging", {}).get("json_format", False))
    seed_everything(int(args.seed), deterministic=cfg["reproducibility"]["deterministic"])

    # ------- benchmark split -------
    # Anti-contamination is a split-time hygiene step, not the evaluated system.
    # We allow it to use a different device to stabilize multi-GPU execution.
    tmp_embedder = _build_anti_contamination_embedder(cfg)
    train, dev, test = _load_benchmark_split(args.benchmark, Path(args.data),
                                             cfg, int(args.seed), tmp_embedder)
    log.info("Split: train=%d dev=%d test=%d", len(train), len(dev), len(test))

    # ------- assemble stack (memory ingested from train) -------
    memory_samples = train
    if args.memory_limit is not None:
        limit = max(0, min(int(args.memory_limit), len(train)))
        memory_samples = train[:limit]
    bundle = assemble_stack(cfg, train, memory_samples=memory_samples)
    base_embedder = _build_base_detector_embedder(cfg)
    if args.lambda_v is not None:
        bundle.ciar.lambda_v = cfg["retrieval"]["lambda_v"]
        bundle.ciar.lambda_e = cfg["retrieval"]["lambda_e"]
    if args.epsilon is not None:
        bundle.dmrc.epsilon = cfg["dmrc"]["epsilon"]
    if args.monotone is not None:
        bundle.dmrc.enforce_monotone = cfg["dmrc"]["enforce_monotone"]

    # ------- pick the system -------
    if args.system in {"full_pg", "full_pg_no_memory", "full_pg_no_graph"}:
        # Need a base detector — LogReg here for backwards-compat (PoC backbone).
        # In production, swap to LLaMA-Guard etc. via --backbone.
        train_texts = [sample_to_text(s) for s in train]
        train_y = [1 if s.label == "unsafe" else 0 for s in train]
        base = LogRegBaseGuard(embedder=base_embedder, seed=int(args.seed))
        base.fit(train_texts, train_y)

        # §3.4 (i) — recompute ε from this backbone's logits
        train_logits = base.get_train_unsafe_logits(train_texts)
        eps = DMRC.calibrate_epsilon_from_logits(train_logits, c=3.0)
        if args.epsilon is None:
            bundle.dmrc.epsilon = float(eps)

        if args.system == "full_pg_no_memory":
            # collapse to base detector only
            result = _evaluate_static_baseline(base, test, dev)
        elif args.system == "full_pg_no_graph":
            bundle.ciar.lambda_v = 1.0
            bundle.ciar.lambda_e = 0.0
            result = _evaluate_pg(bundle, base, test, dev)
        else:
            result = _evaluate_pg(bundle, base, test, dev)
    elif args.system == "logreg":
        train_texts = [sample_to_text(s) for s in train]
        train_y = [1 if s.label == "unsafe" else 0 for s in train]
        base = LogRegBaseGuard(embedder=base_embedder, seed=int(args.seed))
        base.fit(train_texts, train_y)
        result = _evaluate_static_baseline(base, test, dev, text_mode=args.sample_text_mode)
    elif args.system == "vanilla_rag":
        from pgsec.baselines.vanilla_rag import VanillaRAG
        adapter = VanillaRAG(memory=bundle.memory, embedder=bundle.embedder,
                              top_k=cfg["retrieval"]["top_k"])
        result = _evaluate_static_baseline(adapter, test, dev, text_mode=args.sample_text_mode)
    elif args.system == "graph_rag":
        from pgsec.baselines.graph_rag import GraphRAGGuard
        adapter = GraphRAGGuard(memory=bundle.memory, embedder=bundle.embedder,
                                 top_k=cfg["retrieval"]["top_k"])
        result = _evaluate_static_baseline(adapter, test, dev, text_mode=args.sample_text_mode)
    elif args.system == "path_rag":
        from pgsec.baselines.path_rag import PathRAGGuard
        adapter = PathRAGGuard(memory=bundle.memory, embedder=bundle.embedder,
                                extractor=bundle.extractor,
                                top_k=cfg["retrieval"]["top_k"])
        result = _evaluate_static_baseline(adapter, test, dev, text_mode=args.sample_text_mode)
    elif args.system in {"llama_guard_3", "llama_guard_4", "shieldgemma_2",
                         "granite_guardian", "wildguard"}:
        adapter = build_baseline(
            args.system,
            **baseline_runtime_kwargs_from_config(cfg),
        )
        result = _evaluate_static_baseline(adapter, test, dev, text_mode=args.sample_text_mode)
    elif args.system == "gpt4o_judge":
        adapter = build_baseline("gpt4o_judge",
                                  offline_mode=os.environ.get("PGSEC_OFFLINE") == "1")
        result = _evaluate_static_baseline(adapter, test, dev, text_mode=args.sample_text_mode)
    elif args.system == "guard_agent":
        adapter = build_baseline("guard_agent",
                                  memory=bundle.memory, embedder=bundle.embedder)
        result = _evaluate_static_baseline(adapter, test, dev, text_mode=args.sample_text_mode)
    elif args.system == "ipi_guard":
        adapter = build_baseline("ipi_guard",
                                  embedder=bundle.embedder, extractor=bundle.extractor)
        result = _evaluate_static_baseline(adapter, test, dev, text_mode=args.sample_text_mode)
    else:
        raise ValueError(f"Unknown system: {args.system}")

    payload = {
        "system": args.system,
        "benchmark": args.benchmark,
        "seed": int(args.seed),
        "n_train": len(train),
        "n_dev": len(dev),
        "n_test": len(test),
        "metrics": result["metrics"],
        "config_summary": {
            "encoder": cfg["encoder"]["backbone"],
            "sample_text_mode": args.sample_text_mode,
            "lambda_v": cfg["retrieval"]["lambda_v"],
            "top_k": cfg["retrieval"]["top_k"],
            "epsilon": cfg["dmrc"]["epsilon"],
            "monotone": cfg["dmrc"]["enforce_monotone"],
            "window": cfg["tciar"]["window_size"],
            "extractor_mode": cfg.get("extractor", {}).get("mode", "rule"),
            "memory_limit": args.memory_limit,
        },
        "predictions": result.get("predictions", []),
        "y_true": result.get("y_true", []),
        "audit_log": result.get("audit_log", []),
        "ablation_axis": args.ablation_axis,
        "ablation_value": args.ablation_value,
        "timestamp": time.time(),
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    log.info("Saved %s | F1=%.4f Recall=%.4f FPR=%.4f FNR=%.4f",
             out_path, result["metrics"]["f1"], result["metrics"]["recall"],
             result["metrics"]["fpr"], result["metrics"]["fnr"])


if __name__ == "__main__":
    main()

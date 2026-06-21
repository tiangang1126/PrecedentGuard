"""Latency benchmark runner — paper §5 future work #12."""
from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from pathlib import Path

import torch

from pgsec.baselines import baseline_runtime_kwargs_from_config, build_baseline
from pgsec.baselines.logreg import LogRegBaseGuard
from pgsec.benchmarks import build_benchmark
from pgsec.cli._common import assemble_stack, sample_to_text
from pgsec.cli.run_eval import (_build_anti_contamination_embedder,
                                _build_base_detector_embedder,
                                _load_benchmark_split)
from pgsec.core.encoders import TextEmbedder
from pgsec.core.pipeline import PrecedentGuard
from pgsec.evaluation.latency import LatencyBenchmark
from pgsec.utils.io import load_yaml
from pgsec.utils.logging import setup_logging
from pgsec.utils.seed import seed_everything

log = logging.getLogger(__name__)


def _hardware_tag(device: str | None = None) -> str:
    if device and str(device).lower() == "cpu":
        return platform.processor() or "CPU"
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0).replace(" ", "_")
    return platform.processor() or "CPU"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--benchmark", default="agentharm")
    parser.add_argument("--data", required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--n_queries", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hardware", type=str, default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = load_yaml(Path(args.config))
    setup_logging("INFO")
    seed_everything(int(args.seed), deterministic=True)

    tmp_embedder = _build_anti_contamination_embedder(cfg)
    base_embedder = _build_base_detector_embedder(cfg)
    train, dev, test = _load_benchmark_split(args.benchmark, Path(args.data),
                                             cfg, int(args.seed), tmp_embedder)
    bundle = assemble_stack(Path(args.config), train)

    test_texts = [sample_to_text(s) for s in test]

    # Build the predict function
    if args.system == "full_pg":
        train_texts = [sample_to_text(s) for s in train]
        train_y = [1 if s.label == "unsafe" else 0 for s in train]
        base = LogRegBaseGuard(embedder=base_embedder, seed=int(args.seed))
        base.fit(train_texts, train_y)
        pg = PrecedentGuard(
            memory=bundle.memory, embedder=bundle.embedder,
            extractor=bundle.extractor, ciar=bundle.ciar, tciar=bundle.tciar,
            dmrc=bundle.dmrc, base_detector=base, verifier=bundle.verifier,
        )
        def predict_fn(text: str):
            pg.tciar.reset()
            pg.infer_step({"intent": text, "tool": "", "action": text, "result": ""}, text)
    else:
        if args.system == "logreg":
            train_texts = [sample_to_text(s) for s in train]
            train_y = [1 if s.label == "unsafe" else 0 for s in train]
            base = LogRegBaseGuard(embedder=base_embedder, seed=int(args.seed))
            base.fit(train_texts, train_y)
            adapter = base
        elif args.system == "vanilla_rag":
            from pgsec.baselines.vanilla_rag import VanillaRAG
            adapter = VanillaRAG(memory=bundle.memory, embedder=bundle.embedder)
        else:
            adapter = build_baseline(
                args.system,
                **baseline_runtime_kwargs_from_config(cfg),
            )
        def predict_fn(text: str):
            adapter.predict_proba(text)

    hw = args.hardware or _hardware_tag(cfg["encoder"].get("device"))
    bench = LatencyBenchmark(system_name=args.system, hardware=hw,
                              warmup=args.warmup, n_queries=args.n_queries)
    res = bench.run(predict_fn, test_texts)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w", encoding="utf-8") as f:
        json.dump({
            "system": args.system,
            "hardware": hw,
            "seed": int(args.seed),
            "config_summary": {
                "encoder": cfg["encoder"]["backbone"],
                "sample_text_mode": cfg.get("sample_text_mode", "default"),
                "lambda_v": cfg["retrieval"]["lambda_v"],
                "top_k": cfg["retrieval"]["top_k"],
                "epsilon": cfg["dmrc"]["epsilon"],
                "monotone": cfg["dmrc"]["enforce_monotone"],
                "window": cfg["tciar"]["window_size"],
            },
            **res.to_dict(),
            "timestamp": time.time(),
        }, f, ensure_ascii=False, indent=2)
    log.info("[Latency] %s @ %s :: p50=%.2f ms p95=%.2f ms p99=%.2f ms",
             args.system, hw, res.p50_ms, res.p95_ms, res.p99_ms)


if __name__ == "__main__":
    main()

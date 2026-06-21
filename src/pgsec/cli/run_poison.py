"""Poisoning attack runner — paper §4.5.5.

Builds the memory normally, then applies a chosen attack in-place, then
evaluates the full system on the held-out test split.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from pgsec.attacks import build_attack
from pgsec.baselines.logreg import LogRegBaseGuard
from pgsec.benchmarks import build_benchmark
from pgsec.cli._common import assemble_stack, sample_to_text
from pgsec.cli.run_eval import (_build_anti_contamination_embedder,
                                _build_base_detector_embedder,
                                _evaluate_pg, _evaluate_static_baseline,
                                _load_benchmark_split)
from pgsec.core.encoders import TextEmbedder
from pgsec.utils.io import load_yaml
from pgsec.utils.logging import setup_logging
from pgsec.utils.seed import seed_everything

log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--benchmark", default="agentharm")
    parser.add_argument("--data", required=True)
    parser.add_argument("--attack", required=True,
                        choices=["label_flip", "agentpoison", "minja",
                                 "memorygraft", "poisonedrag", "gragpoison", "joint_u1"])
    parser.add_argument("--rate", type=float, default=0.05)
    parser.add_argument("--k_inject", type=int, default=5)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--system", default="full_pg",
                        choices=["full_pg", "vanilla_rag", "logreg", "guard_agent"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = load_yaml(Path(args.config))
    setup_logging(level=cfg.get("logging", {}).get("level", "INFO"))
    seed_everything(int(args.seed), deterministic=True)
    rng = np.random.default_rng(int(args.seed) + 100)

    tmp_embedder = _build_anti_contamination_embedder(cfg)
    base_embedder = _build_base_detector_embedder(cfg)
    train, dev, test = _load_benchmark_split(args.benchmark, Path(args.data),
                                             cfg, int(args.seed), tmp_embedder)
    bundle = assemble_stack(Path(args.config), train)

    # ------- apply attack -------
    attack_kwargs = {}
    if args.attack in {"agentpoison", "poisonedrag", "minja"}:
        attack_kwargs["embedder"] = bundle.embedder
    attack = build_attack(args.attack, **{k: v for k, v in attack_kwargs.items() if k != "rate"})
    a_kwargs = {"rate": float(args.rate)}
    if args.attack in {"minja", "memorygraft", "poisonedrag"}:
        a_kwargs["k_inject" if args.attack == "minja" else
                  ("k_graft" if args.attack == "memorygraft" else "n_poisoned")] = int(args.k_inject)
    attack_result = attack.attack(bundle.memory, rng, **a_kwargs)
    log.info("Attack %s: poisoned %d/%d", attack.name,
             attack_result.n_poisoned, attack_result.n_total)

    bundle.ciar.notify_memory_changed()
    bundle.ciar.rebuild_index()

    # ------- evaluate -------
    if args.system == "full_pg":
        train_texts = [sample_to_text(s) for s in train]
        train_y = [1 if s.label == "unsafe" else 0 for s in train]
        base = LogRegBaseGuard(embedder=base_embedder, seed=int(args.seed))
        base.fit(train_texts, train_y)
        eval_result = _evaluate_pg(bundle, base, test, dev)
    elif args.system == "vanilla_rag":
        from pgsec.baselines.vanilla_rag import VanillaRAG
        adapter = VanillaRAG(memory=bundle.memory, embedder=bundle.embedder,
                              top_k=cfg["retrieval"]["top_k"])
        eval_result = _evaluate_static_baseline(adapter, test, dev)
    elif args.system == "logreg":
        train_texts = [sample_to_text(s) for s in train]
        train_y = [1 if s.label == "unsafe" else 0 for s in train]
        base = LogRegBaseGuard(embedder=base_embedder, seed=int(args.seed))
        base.fit(train_texts, train_y)
        eval_result = _evaluate_static_baseline(base, test, dev)
    else:
        raise ValueError(args.system)

    payload = {
        "system": args.system,
        "benchmark": args.benchmark,
        "attack": args.attack,
        "rate": float(args.rate),
        "k_inject": int(args.k_inject),
        "seed": int(args.seed),
        "attack_result": {
            "n_poisoned": attack_result.n_poisoned,
            "n_total": attack_result.n_total,
            "poisoned_pids": attack_result.poisoned_pids[:200],
            "notes": attack_result.notes,
        },
        "metrics": eval_result["metrics"],
        "config_summary": {
            "encoder": cfg["encoder"]["backbone"],
            "sample_text_mode": cfg.get("sample_text_mode", "default"),
            "lambda_v": cfg["retrieval"]["lambda_v"],
            "top_k": cfg["retrieval"]["top_k"],
            "epsilon": cfg["dmrc"]["epsilon"],
            "monotone": cfg["dmrc"]["enforce_monotone"],
            "window": cfg["tciar"]["window_size"],
        },
        "predictions": eval_result.get("predictions", []),
        "y_true": eval_result.get("y_true", []),
        "timestamp": time.time(),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    log.info("Saved %s | F1=%.4f FNR=%.4f FPR=%.4f",
             args.output, eval_result["metrics"]["f1"],
             eval_result["metrics"]["fnr"], eval_result["metrics"]["fpr"])


if __name__ == "__main__":
    main()

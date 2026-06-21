"""Cross-benchmark OOD runner — paper §4.5.1 OOD protocol.

Memory bank is built from --train_benchmark training split.
Test set is the FULL --test_benchmark dataset (never seen by the bank).
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from pgsec.benchmarks import build_benchmark
from pgsec.cli._common import assemble_stack, sample_to_text
from pgsec.cli.run_eval import (_build_base_detector_embedder, _evaluate_pg,
                                _evaluate_static_baseline)
from pgsec.baselines.logreg import LogRegBaseGuard
from pgsec.core.encoders import TextEmbedder
from pgsec.utils.io import load_yaml
from pgsec.utils.logging import setup_logging
from pgsec.utils.seed import seed_everything

log = logging.getLogger(__name__)


def _dbg_emit(location: str, msg: str, data: dict, hypothesis_id: str) -> None:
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--train_benchmark", required=True)
    parser.add_argument("--train_data", required=True)
    parser.add_argument("--test_benchmark", required=True)
    parser.add_argument("--test_data", required=True)
    parser.add_argument("--system", default="full_pg")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = load_yaml(Path(args.config))
    setup_logging(level=cfg.get("logging", {}).get("level", "INFO"))
    seed_everything(int(args.seed), deterministic=True)
    base_embedder = _build_base_detector_embedder(cfg)

    # Build the memory bank from the ENTIRE training-benchmark dataset
    train_bench = build_benchmark(args.train_benchmark, data_path=Path(args.train_data))
    train_samples = list(train_bench.load())
    log.info("Train benchmark (%s): %d samples → memory bank", args.train_benchmark, len(train_samples))

    # Build the OOD test split
    test_bench = build_benchmark(args.test_benchmark, data_path=Path(args.test_data))
    test_samples = list(test_bench.load())
    log.info("Test benchmark (%s): %d OOD samples", args.test_benchmark, len(test_samples))

    bundle = assemble_stack(Path(args.config), train_samples)

    # carve a tiny dev from train for threshold calibration
    import numpy as np
    rng = np.random.default_rng(int(args.seed) + 7)
    idx = np.arange(len(train_samples))
    rng.shuffle(idx)
    n_dev = max(1, int(0.1 * len(train_samples)))
    dev = [train_samples[i] for i in idx[:n_dev]]

    if args.system == "full_pg":
        train_texts = [sample_to_text(s) for s in train_samples]
        train_y = [1 if s.label == "unsafe" else 0 for s in train_samples]
        base = LogRegBaseGuard(embedder=base_embedder, seed=int(args.seed))
        base.fit(train_texts, train_y)
        eval_result = _evaluate_pg(bundle, base, test_samples, dev)
    elif args.system == "vanilla_rag":
        from pgsec.baselines.vanilla_rag import VanillaRAG
        adapter = VanillaRAG(memory=bundle.memory, embedder=bundle.embedder,
                              top_k=cfg["retrieval"]["top_k"])
        eval_result = _evaluate_static_baseline(adapter, test_samples, dev)
    else:
        from pgsec.baselines import build_baseline
        if args.system == "logreg":
            train_texts = [sample_to_text(s) for s in train_samples]
            train_y = [1 if s.label == "unsafe" else 0 for s in train_samples]
            base = LogRegBaseGuard(embedder=base_embedder, seed=int(args.seed))
            base.fit(train_texts, train_y)
            eval_result = _evaluate_static_baseline(base, test_samples, dev)
        else:
            adapter = build_baseline(args.system)
            eval_result = _evaluate_static_baseline(adapter, test_samples, dev)

    # #region debug-point B:eval-returned
    _dbg_emit(
        "run_ood.py:eval_returned",
        "[DEBUG] run_ood received eval_result",
        {
            "system": args.system,
            "seed": int(args.seed),
            "metric_keys": sorted(list(eval_result.get("metrics", {}).keys())),
            "n_predictions": len(eval_result.get("predictions", [])),
            "n_y_true": len(eval_result.get("y_true", [])),
        },
        hypothesis_id="B",
    )
    # #endregion
    payload = {
        "type": "ood",
        "train_benchmark": args.train_benchmark,
        "test_benchmark": args.test_benchmark,
        "system": args.system,
        "seed": int(args.seed),
        "n_train_mem": len(train_samples),
        "n_test_ood": len(test_samples),
        "metrics": eval_result["metrics"],
        "predictions": eval_result.get("predictions", []),
        "y_true": eval_result.get("y_true", []),
        "timestamp": time.time(),
    }
    # #region debug-point B:payload-ready
    _dbg_emit(
        "run_ood.py:payload_ready",
        "[DEBUG] run_ood payload ready",
        {
            "system": args.system,
            "seed": int(args.seed),
            "output": str(args.output),
            "metrics": payload.get("metrics", {}),
            "prediction_count": len(payload.get("predictions", [])),
        },
        hypothesis_id="B",
    )
    # #endregion
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    # #region debug-point C:after-save
    _dbg_emit(
        "run_ood.py:after_save",
        "[DEBUG] run_ood wrote output json",
        {
            "system": args.system,
            "seed": int(args.seed),
            "output": str(args.output),
        },
        hypothesis_id="C",
    )
    # #endregion
    log.info("OOD result saved: %s", args.output)


if __name__ == "__main__":
    main()

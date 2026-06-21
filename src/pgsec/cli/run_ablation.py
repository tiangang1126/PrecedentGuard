"""Ablation grid runner — paper §4.5.4 (8 axes)."""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from pgsec.utils.io import load_yaml
from pgsec.utils.logging import setup_logging
import yaml

log = logging.getLogger(__name__)

LLAMA_GUARD_4_TEXT_MODE = "with_result"


def _slug(value) -> str:
    return str(value).replace(".", "p").replace("/", "_")


def _apply_axis_value(cfg, axis_name: str, value):
    if axis_name == "lambda_v":
        cfg["retrieval"]["lambda_v"] = float(value)
        cfg["retrieval"]["lambda_e"] = 1.0 - float(value)
    elif axis_name == "epsilon":
        cfg["dmrc"]["epsilon"] = float("inf") if str(value).lower() == "inf" else float(value)
    elif axis_name == "window":
        cfg["tciar"]["window_size"] = 10**9 if str(value).lower() == "full" else int(value)
    elif axis_name == "topk":
        cfg["retrieval"]["top_k"] = int(value)
    elif axis_name == "monotone":
        cfg["dmrc"]["enforce_monotone"] = bool(value)
    elif axis_name == "extractor":
        cfg.setdefault("extractor", {})
        cfg["extractor"]["mode"] = str(value)
    return cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--axis", required=True, type=str,
                        help="Ablation axis name (matches configs/ablation/*.yaml)")
    parser.add_argument("--benchmark", default="agentharm")
    parser.add_argument("--data", required=True, type=str)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[42, 1337, 2024, 7, 99])
    parser.add_argument("--output_root", default="logs/ablation")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    setup_logging("INFO")
    axis_cfg_path = Path(f"configs/ablation/{args.axis}.yaml")
    if not axis_cfg_path.exists():
        raise FileNotFoundError(axis_cfg_path)
    axis_cfg = load_yaml(axis_cfg_path)
    axis_name = axis_cfg["axis_name"]
    values = axis_cfg["values"]
    fixed_params = axis_cfg.get("fixed_params", {})

    out_root = Path(args.output_root) / args.axis
    out_root.mkdir(parents=True, exist_ok=True)
    cfg_root = Path("logs/ablation_configs") / args.axis
    cfg_root.mkdir(parents=True, exist_ok=True)

    py = sys.executable
    for value in values:
        for seed in args.seeds:
            tag = f"{axis_name}_{_slug(value)}_s{seed}"
            output_path = out_root / f"{tag}.json"
            if output_path.exists():
                log.info("Skipping existing %s", output_path)
                continue

            cfg = load_yaml(Path(args.config))
            cfg.setdefault("extractor", {})
            cfg.setdefault("retrieval", {})
            cfg.setdefault("tciar", {})
            cfg.setdefault("dmrc", {})
            cfg.setdefault("data", {})
            for key, fixed_value in fixed_params.items():
                if key == "lambda_v":
                    cfg["retrieval"]["lambda_v"] = float(fixed_value)
                    cfg["retrieval"]["lambda_e"] = 1.0 - float(fixed_value)
                elif key == "epsilon":
                    cfg["dmrc"]["epsilon"] = float("inf") if str(fixed_value).lower() == "inf" else float(fixed_value)
                elif key == "topk":
                    cfg["retrieval"]["top_k"] = int(fixed_value)
                elif key == "window":
                    cfg["tciar"]["window_size"] = 10**9 if str(fixed_value).lower() == "full" else int(fixed_value)
                elif key == "monotone":
                    cfg["dmrc"]["enforce_monotone"] = bool(fixed_value)
                elif key == "extractor":
                    cfg["extractor"]["mode"] = str(fixed_value)
                elif key == "llm_fallback_model":
                    cfg["extractor"]["llm_fallback_model"] = str(fixed_value)

            cfg = _apply_axis_value(cfg, axis_name, value)
            cfg_path = cfg_root / f"{tag}.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

            system = "full_pg"
            sample_text_mode = None
            memory_limit = None
            if axis_name == "backbone":
                system = str(value)
                if system == "llama_guard_4":
                    sample_text_mode = LLAMA_GUARD_4_TEXT_MODE
            elif axis_name == "memory_size":
                memory_limit = int(value)
                if memory_limit == 0:
                    system = "full_pg_no_memory"
                    memory_limit = None

            cmd = [
                py, "scripts/run_module_with_cpu_fallback.py",
                "--module", "pgsec.cli.run_eval",
                "--config", str(cfg_path),
                "--system-tag", f"week3_{args.axis}_{_slug(value)}",
                "--",
                "--benchmark", args.benchmark,
                "--data", args.data,
                "--system", system,
                "--seed", str(seed),
                "--output", str(output_path),
                "--ablation_axis", str(axis_name),
                "--ablation_value", str(value),
            ]
            if sample_text_mode:
                cmd += ["--sample-text-mode", sample_text_mode]
            if memory_limit is not None:
                cmd += ["--memory_limit", str(memory_limit)]

            log.info("Running %s", " ".join(cmd))
            subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()

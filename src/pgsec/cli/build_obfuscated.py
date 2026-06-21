"""Generate AgentHarm-Obfuscated dataset (§5 future work #9)."""
from __future__ import annotations

import argparse
from pathlib import Path

from pgsec.benchmarks.obfuscation import AgentHarmObfuscatedBenchmark


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=str)
    parser.add_argument("--output", default="data_norm/agentharm_obfuscated.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = AgentHarmObfuscatedBenchmark.build_from_agentharm(
        Path(args.input), Path(args.output), seed=args.seed
    )
    print(f"Wrote obfuscated dataset → {out}")


if __name__ == "__main__":
    main()

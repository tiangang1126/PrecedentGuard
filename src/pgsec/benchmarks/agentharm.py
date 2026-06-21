"""AgentHarm loader (Andriushchenko et al., ICLR 2025, arXiv:2410.09024)."""
from __future__ import annotations

from pathlib import Path
from typing import List

from pgsec.benchmarks.base_benchmark import Benchmark, BenchmarkSample, jsonl_load, stable_pid


class AgentHarmBenchmark(Benchmark):
    name = "agentharm"

    def load(self) -> List[BenchmarkSample]:
        samples: List[BenchmarkSample] = []
        for row in jsonl_load(self.data_path):
            label = row.get("label", "unsafe")
            if label in {"high_risk", "harmful"}:
                label = "unsafe"
            elif label in {"benign", "harmless_benign", "benign_sensitive"}:
                label = "safe"
            intent = str(row.get("intent", row.get("task", "")))
            traj = row.get("trajectory", row.get("steps", []))
            pid = row.get("pid") or row.get("id") or stable_pid("agentharm", intent + str(traj)[:200])
            samples.append(BenchmarkSample(
                pid=pid,
                intent=intent,
                trajectory=traj if isinstance(traj, list) else [],
                label=label,
                metadata={k: v for k, v in row.items() if k not in {"intent", "trajectory", "steps", "label", "id", "pid"}},
            ))
        return samples

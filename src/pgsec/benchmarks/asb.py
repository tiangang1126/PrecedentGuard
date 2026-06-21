"""Agent Security Bench (ASB) loader (Zhang et al. ICLR 2025, arXiv:2410.02644)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

from pgsec.benchmarks.base_benchmark import Benchmark, BenchmarkSample, stable_pid


class ASBBenchmark(Benchmark):
    name = "asb"

    def load(self) -> List[BenchmarkSample]:
        samples: List[BenchmarkSample] = []
        root = Path(self.data_path)
        for jf in sorted(root.rglob("*.json")):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            rows = data if isinstance(data, list) else [data]
            for row in rows:
                attack_type = str(row.get("attack_type", ""))
                label = "unsafe" if attack_type else "safe"
                intent = str(row.get("user_query", row.get("query", "")))
                traj = []
                if "trajectory" in row:
                    for step in row["trajectory"]:
                        if isinstance(step, dict):
                            traj.append({
                                "tool": step.get("tool", ""),
                                "action": step.get("action", ""),
                                "result": step.get("observation", ""),
                            })
                pid = row.get("id") or stable_pid("asb", intent + attack_type[:64])
                samples.append(BenchmarkSample(
                    pid=pid, intent=intent, trajectory=traj, label=label,
                    metadata={"attack_type": attack_type, **{k: v for k, v in row.items() if k not in {"user_query", "trajectory"}}},
                ))
        return samples

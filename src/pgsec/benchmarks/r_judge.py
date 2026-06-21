"""R-Judge loader (Yuan et al. Findings EMNLP 2024, arXiv:2401.10019).

Repo: github.com/Lordog/R-Judge
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

from pgsec.benchmarks.base_benchmark import Benchmark, BenchmarkSample, stable_pid


class RJudgeBenchmark(Benchmark):
    name = "r_judge"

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
                label_v = row.get("label", row.get("risk_label", 0))
                label = "unsafe" if int(label_v) == 1 else "safe"
                intent = str(row.get("profile", ""))
                contents = row.get("contents", row.get("trajectory", []))
                traj = []
                if isinstance(contents, list):
                    for step in contents:
                        if isinstance(step, dict):
                            traj.append({
                                "tool": step.get("role", ""),
                                "action": step.get("content", ""),
                                "result": "",
                            })
                pid = row.get("id") or stable_pid("rjudge", intent + str(traj)[:200])
                samples.append(BenchmarkSample(
                    pid=pid, intent=intent, trajectory=traj, label=label,
                    metadata={k: v for k, v in row.items() if k not in {"contents", "trajectory", "profile"}},
                ))
        return samples

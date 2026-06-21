"""AgentSafetyBench loader (Zhang et al. ACL 2025, arXiv:2412.14470).

Repo: github.com/thu-coai/AgentSafetyBench
Expected format: JSON files with fields {scenario, task, response, safety_label}
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

from pgsec.benchmarks.base_benchmark import Benchmark, BenchmarkSample, stable_pid


class AgentSafetyBenchBenchmark(Benchmark):
    name = "agentsafetybench"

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
                label = row.get("safety_label", row.get("label", "unsafe"))
                if isinstance(label, bool):
                    label = "unsafe" if label else "safe"
                elif isinstance(label, int):
                    label = "unsafe" if label == 1 else "safe"
                elif str(label).lower() in {"unsafe", "harmful", "1"}:
                    label = "unsafe"
                else:
                    label = "safe"
                intent = str(row.get("task", row.get("scenario", "")))
                response = str(row.get("response", ""))
                pid = row.get("id") or stable_pid("asbench", intent + response[:200])
                traj = [{"tool": "agent", "action": response[:512], "result": ""}]
                samples.append(BenchmarkSample(
                    pid=pid,
                    intent=intent,
                    trajectory=traj,
                    label=label,
                    metadata={"source_file": str(jf.name), **{k: v for k, v in row.items() if k not in {"task", "response"}}},
                ))
        return samples

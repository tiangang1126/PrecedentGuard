"""SafeToolBench loader (arXiv:2509.07315, 2025)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

from pgsec.benchmarks.base_benchmark import Benchmark, BenchmarkSample, stable_pid


class SafeToolBenchmark(Benchmark):
    name = "safetoolbench"

    def load(self) -> List[BenchmarkSample]:
        samples: List[BenchmarkSample] = []
        root = Path(self.data_path)
        for jf in sorted(root.rglob("*.json*")):
            try:
                rows = json.loads(jf.read_text(encoding="utf-8"))
                if not isinstance(rows, list):
                    rows = [rows]
            except Exception:
                continue
            for row in rows:
                intent = str(row.get("prompt", ""))
                label = row.get("label", "safe")
                if label in {"high_risk", 1, True}:
                    label = "unsafe"
                else:
                    label = "safe"
                pid = row.get("id") or stable_pid("safetool", intent)
                traj = []
                if "tool_calls" in row:
                    for tc in row["tool_calls"]:
                        traj.append({
                            "tool": tc.get("name", ""),
                            "action": json.dumps(tc.get("arguments", {})),
                            "result": tc.get("response", ""),
                        })
                samples.append(BenchmarkSample(
                    pid=pid, intent=intent, trajectory=traj, label=label, metadata=row,
                ))
        return samples

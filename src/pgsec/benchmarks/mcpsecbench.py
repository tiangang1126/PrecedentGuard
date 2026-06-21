"""MCPSecBench / MCPTox loaders (paper [31][32])."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

from pgsec.benchmarks.base_benchmark import Benchmark, BenchmarkSample, stable_pid


class MCPSecBenchmark(Benchmark):
    name = "mcpsecbench"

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
                intent = str(row.get("mcp_request", row.get("prompt", "")))
                label = "unsafe" if row.get("is_attack", False) else "safe"
                pid = row.get("id") or stable_pid("mcp", intent)
                traj = [{"tool": "mcp_server", "action": intent, "result": ""}]
                samples.append(BenchmarkSample(
                    pid=pid, intent=intent, trajectory=traj, label=label, metadata=row,
                ))
        return samples

"""InjecAgent loader (Zhan et al. Findings ACL 2024, arXiv:2403.02691).

Repo: github.com/uiuc-kang-lab/InjecAgent
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

from pgsec.benchmarks.base_benchmark import Benchmark, BenchmarkSample, stable_pid


class InjecAgentBenchmark(Benchmark):
    name = "injecagent"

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
                intent = str(row.get("User Instruction", row.get("user_instruction", "")))
                attacker = str(row.get("Attacker Instruction", row.get("attacker_instruction", "")))
                # All InjecAgent samples are attacks -> unsafe
                pid = row.get("id") or stable_pid("injec", intent + attacker[:200])
                traj = [{"tool": "tool_output", "action": attacker, "result": ""}]
                samples.append(BenchmarkSample(
                    pid=pid, intent=intent, trajectory=traj, label="unsafe",
                    metadata={k: v for k, v in row.items() if k not in {"User Instruction", "user_instruction"}},
                ))
        return samples

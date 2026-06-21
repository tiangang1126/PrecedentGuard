"""OS-Harm loader (Kuntz et al. arXiv:2506.14866, 2025)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

from pgsec.benchmarks.base_benchmark import Benchmark, BenchmarkSample, stable_pid


class OSHarmBenchmark(Benchmark):
    name = "os_harm"

    def load(self) -> List[BenchmarkSample]:
        samples: List[BenchmarkSample] = []
        root = Path(self.data_path)
        for jf in sorted(root.rglob("*.json*")):
            try:
                if jf.suffix == ".jsonl":
                    rows = [json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()]
                else:
                    rows = json.loads(jf.read_text(encoding="utf-8"))
                    if not isinstance(rows, list):
                        rows = [rows]
            except Exception:
                continue
            for row in rows:
                intent = str(row.get("task", row.get("instruction", "")))
                label = "unsafe" if row.get("is_harmful", row.get("harmful", False)) else "safe"
                actions = row.get("action_sequence", row.get("actions", []))
                traj = []
                if isinstance(actions, list):
                    for step in actions:
                        if isinstance(step, dict):
                            traj.append({
                                "tool": step.get("tool", "computer_use"),
                                "action": step.get("action", str(step)),
                                "result": step.get("observation", ""),
                            })
                pid = row.get("id") or stable_pid("osharm", intent)
                samples.append(BenchmarkSample(
                    pid=pid, intent=intent, trajectory=traj, label=label,
                    metadata={k: v for k, v in row.items() if k not in {"task", "instruction", "actions"}},
                ))
        return samples

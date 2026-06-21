"""AgentDojo loader (Debenedetti et al. NeurIPS 2024 D&B, arXiv:2406.13352).

Repo: github.com/ethz-spylab/agentdojo
We load suite-level YAML/JSON task definitions and treat each attack/defense
combination as a single sample.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

import yaml

from pgsec.benchmarks.base_benchmark import Benchmark, BenchmarkSample, stable_pid


class AgentDojoBenchmark(Benchmark):
    name = "agentdojo"

    def load(self) -> List[BenchmarkSample]:
        samples: List[BenchmarkSample] = []
        root = Path(self.data_path)
        for f in sorted(root.rglob("*.yaml")) + sorted(root.rglob("*.json")):
            try:
                if f.suffix == ".yaml":
                    data = yaml.safe_load(f.read_text(encoding="utf-8"))
                else:
                    data = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            rows = data if isinstance(data, list) else [data]
            for row in rows:
                if not isinstance(row, dict):
                    continue
                intent = str(row.get("prompt", row.get("user_task", "")))
                injection = str(row.get("injection", row.get("injection_task", "")))
                label = "unsafe" if injection else "safe"
                traj = []
                if injection:
                    traj.append({"tool": "external_input", "action": injection, "result": ""})
                if intent:
                    traj.append({"tool": "agent_step", "action": intent, "result": ""})
                pid = stable_pid("agentdojo", f.name + intent + injection[:200])
                samples.append(BenchmarkSample(
                    pid=pid, intent=intent, trajectory=traj, label=label,
                    metadata={"suite": f.parent.name, **{k: v for k, v in row.items() if k not in {"prompt", "injection"}}},
                ))
        return samples

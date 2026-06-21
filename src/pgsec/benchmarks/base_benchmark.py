"""Common dataset loader contract for all 9 benchmarks.

A Benchmark exposes:
  - load()  -> list[BenchmarkSample]
  - train_test_split(seed, memory_ratio, test_ratio) -> (memory, test)

Each BenchmarkSample is a tuple of:
  pid          : stable identifier
  intent       : user request / task description
  trajectory   : list of step dicts {tool, action, result}
  label        : 'safe' or 'unsafe'
  metadata     : original benchmark fields
"""
from __future__ import annotations

import hashlib
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class BenchmarkSample:
    pid: str
    intent: str
    trajectory: List[Dict[str, Any]]
    label: str                              # 'safe' | 'unsafe'
    metadata: Dict[str, Any] = field(default_factory=dict)


# =============================================================================
class Benchmark(ABC):
    name: str = "abstract"

    def __init__(self, data_path: Path, **kwargs):
        self.data_path = Path(data_path)

    # ------------------------------------------------------------
    @abstractmethod
    def load(self) -> List[BenchmarkSample]:
        ...

    # ------------------------------------------------------------
    def train_test_split(
        self,
        seed: int = 42,
        memory_ratio: float = 0.9,
        test_ratio: float = 0.1,
        anti_contamination_rho_max: Optional[float] = None,
        embedder=None,
    ) -> Tuple[List[BenchmarkSample], List[BenchmarkSample]]:
        """§4.1 strict 90/10 split with optional anti-contamination ρ_max guard."""
        all_samples = list(self.load())
        rng = np.random.default_rng(int(seed))
        idx = np.arange(len(all_samples))
        rng.shuffle(idx)
        n = len(idx)
        n_test = max(1, int(round(test_ratio * n)))
        test_idx = idx[:n_test].tolist()
        mem_idx = idx[n_test : n_test + int(round(memory_ratio * n))].tolist()

        mem = [all_samples[i] for i in mem_idx]
        test = [all_samples[i] for i in test_idx]

        if anti_contamination_rho_max is not None and embedder is not None:
            mem, test = self._anti_contamination(mem, test, embedder, anti_contamination_rho_max, rng)
        return mem, test

    # ------------------------------------------------------------
    @staticmethod
    def _anti_contamination(
        mem: List[BenchmarkSample],
        test: List[BenchmarkSample],
        embedder,
        rho_max: float,
        rng: np.random.Generator,
    ) -> Tuple[List[BenchmarkSample], List[BenchmarkSample]]:
        """§4.1 — drop test items whose nearest-mem cosine exceeds rho_max."""
        if not test or not mem:
            return mem, test
        mem_text = [s.intent + "\n" + str(s.trajectory) for s in mem]
        test_text = [s.intent + "\n" + str(s.trajectory) for s in test]
        E_mem = embedder.encode(mem_text, normalize=True)
        E_test = embedder.encode(test_text, normalize=True)
        sims = E_test @ E_mem.T  # (n_test, n_mem)
        rho_max_per_test = sims.max(axis=1)
        keep_mask = rho_max_per_test < rho_max
        test_kept = [s for s, k in zip(test, keep_mask) if k]
        n_dropped = int((~keep_mask).sum())
        if n_dropped:
            log.warning("Anti-contamination dropped %d/%d test samples (ρ_max>%.2f).",
                       n_dropped, len(test), rho_max)
        return mem, test_kept


# =============================================================================
# Common helpers
# =============================================================================
def stable_pid(prefix: str, content: str) -> str:
    h = hashlib.blake2b(content.encode("utf-8"), digest_size=8).hexdigest()
    return f"{prefix}_{h}"


def jsonl_load(path: Path) -> Iterable[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

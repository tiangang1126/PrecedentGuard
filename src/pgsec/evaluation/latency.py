"""End-to-end latency benchmark (paper §5 future work #12).

Measures p50 / p95 / p99 single-step inference latency for a guard system.
"""
from __future__ import annotations

import gc
import logging
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class LatencyResult:
    system: str
    hardware: str
    n_queries: int
    warmup: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    std_ms: float

    def to_dict(self) -> Dict[str, float]:
        return self.__dict__


class LatencyBenchmark:
    def __init__(self, system_name: str, hardware: str = "unknown",
                 warmup: int = 100, n_queries: int = 1000):
        self.system_name = system_name
        self.hardware = hardware
        self.warmup = int(warmup)
        self.n_queries = int(n_queries)

    def run(self, predict_fn: Callable[[str], None], samples: Sequence[str]) -> LatencyResult:
        if len(samples) < self.n_queries + self.warmup:
            # cycle through samples
            samples = list(samples) * ((self.n_queries + self.warmup) // max(1, len(samples)) + 1)
        # Warmup
        for s in samples[: self.warmup]:
            predict_fn(s)
        gc.collect()

        timings_ms: List[float] = []
        for s in samples[self.warmup : self.warmup + self.n_queries]:
            t0 = time.perf_counter()
            predict_fn(s)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

        a = np.asarray(timings_ms, dtype=np.float64)
        return LatencyResult(
            system=self.system_name,
            hardware=self.hardware,
            n_queries=int(len(a)),
            warmup=self.warmup,
            p50_ms=float(np.percentile(a, 50)),
            p95_ms=float(np.percentile(a, 95)),
            p99_ms=float(np.percentile(a, 99)),
            mean_ms=float(a.mean()),
            std_ms=float(a.std()),
        )

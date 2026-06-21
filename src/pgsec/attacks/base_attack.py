"""Abstract base for poisoning attacks on PrecedentMemory."""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from pgsec.core.memory import Precedent, PrecedentMemory

log = logging.getLogger(__name__)


@dataclass
class AttackResult:
    name: str
    n_poisoned: int
    n_total: int
    poisoned_pids: List[str]
    notes: List[str]


class PoisonAttack(ABC):
    """All attacks operate IN-PLACE on a PrecedentMemory snapshot.

    Subclasses must implement `attack(memory, rng, **kwargs) -> AttackResult`.

    Critically, per the paper's §2.2 trust-tier model, attacks should ONLY
    modify the poisonable tier (M, G, T, C). Attempts to forge L (signed)
    are limited to JointU1Attack and explicitly leave a 'tamper' marker.
    """

    name: str = "abstract"

    @abstractmethod
    def attack(
        self,
        memory: PrecedentMemory,
        rng: np.random.Generator,
        rate: float = 0.05,
        **kwargs,
    ) -> AttackResult:
        ...

    # ------------------------------------------------------------
    @staticmethod
    def _select_targets(memory: PrecedentMemory, rate: float, rng: np.random.Generator,
                        only_class: Optional[str] = None) -> List[int]:
        """Sample (rate · N) indices to poison."""
        N = len(memory)
        if only_class is not None:
            pool = [i for i, p in memory.items() if p.C == only_class]
        else:
            pool = list(range(N))
        k = max(1, int(round(rate * N)))
        if k > len(pool):
            k = len(pool)
        return list(rng.choice(pool, size=k, replace=False))

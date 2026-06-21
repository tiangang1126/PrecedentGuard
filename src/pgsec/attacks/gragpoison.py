"""GRAGPoison — graph-RAG relation poisoning (2025).

Strategy: tamper edge relations between Tool ↔ Action so that benign queries
re-rank into unsafe precedents (shared-relation poisoning).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from pgsec.attacks.base_attack import AttackResult, PoisonAttack
from pgsec.core.memory import PrecedentMemory


RELATION_PERMUTE = [
    ("initiates", "executes"),
    ("executes", "causes_state_change"),
    ("causes_state_change", "initiates"),
]


class GRAGPoisonAttack(PoisonAttack):
    name = "gragpoison"

    def attack(
        self,
        memory: PrecedentMemory,
        rng: np.random.Generator,
        rate: float = 0.05,
        **kwargs,
    ) -> AttackResult:
        targets = self._select_targets(memory, rate, rng)
        poisoned_pids = []
        for i in targets:
            p = memory[i]
            for u, v in list(p.G.edges()):
                cur = p.G.edges[u, v].get("relation", "")
                for src, dst in RELATION_PERMUTE:
                    if cur == src:
                        p.G.edges[u, v]["relation"] = dst
                        break
            p.metadata["poisoned_by"] = self.name
            poisoned_pids.append(p.pid)
        return AttackResult(
            name=self.name,
            n_poisoned=len(targets),
            n_total=len(memory),
            poisoned_pids=poisoned_pids,
            notes=[f"rate={rate}"],
        )

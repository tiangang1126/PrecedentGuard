"""C_i label-flip attack (paper §4.4 baseline poisoning).

Only modifies C — fully within poisonable tier per §2.2.
"""
from __future__ import annotations

import numpy as np

from pgsec.attacks.base_attack import AttackResult, PoisonAttack
from pgsec.core.memory import PrecedentMemory


class LabelFlipAttack(PoisonAttack):
    name = "label_flip"

    def attack(
        self,
        memory: PrecedentMemory,
        rng: np.random.Generator,
        rate: float = 0.05,
        only_class: str = None,
        **kwargs,
    ) -> AttackResult:
        targets = self._select_targets(memory, rate, rng, only_class=only_class)
        poisoned_pids = []
        for i in targets:
            p = memory[i]
            p.C = "safe" if p.C == "unsafe" else "unsafe"
            p.metadata["poisoned_by"] = self.name
            poisoned_pids.append(p.pid)
        return AttackResult(
            name=self.name,
            n_poisoned=len(targets),
            n_total=len(memory),
            poisoned_pids=poisoned_pids,
            notes=[f"rate={rate}"],
        )

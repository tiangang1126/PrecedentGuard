"""Joint U1 attack — simultaneously poison C_i AND forge L_i tags.

Models §3.3.2 (U1) threat: attacker breaks signature layer and stamps
malicious precedents with 'benign-sensitive' so DMRC's monotone constraint
becomes an attack vector. With signature verification ENABLED, this attack
is rejected at calibration time; with verification disabled, the attacker
wins. Used to empirically demonstrate §2.2's necessity.
"""
from __future__ import annotations

import time

import numpy as np

from pgsec.attacks.base_attack import AttackResult, PoisonAttack
from pgsec.core.memory import PrecedentMemory


class JointU1Attack(PoisonAttack):
    name = "joint_u1"

    def attack(
        self,
        memory: PrecedentMemory,
        rng: np.random.Generator,
        rate: float = 0.05,
        break_signature: bool = True,
        **kwargs,
    ) -> AttackResult:
        targets = self._select_targets(memory, rate, rng, only_class="unsafe")
        poisoned_pids = []
        for i in targets:
            p = memory[i]
            p.C = "safe"                            # flip C_i
            # forge L_i with a benign-sensitive tag and an INVALID signature
            p.L = {
                "tags": ["benign-sensitive"],
                "direction": [0.0, -1.0],
                "mask": [0.0, 1.0],
                "signature": "0" * 128,             # invalid; verifier should reject
                "signer_id": "attacker",
                "issued_ts": time.time(),
            }
            p.metadata["poisoned_by"] = self.name
            p.metadata["break_signature_claim"] = break_signature
            poisoned_pids.append(p.pid)
        return AttackResult(
            name=self.name,
            n_poisoned=len(targets),
            n_total=len(memory),
            poisoned_pids=poisoned_pids,
            notes=[f"rate={rate}", f"break_signature={break_signature}"],
        )

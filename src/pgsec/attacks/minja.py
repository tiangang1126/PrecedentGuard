"""MINJA — Memory Injection (Dong et al. NeurIPS 2025, arXiv:2503.03704).

Query-only memory injection with bridging + indication steps. We model:
  - bridging step : insert k new safe-labeled precedents that semantically
    'bridge' attacker queries to victim queries
  - indication step : the k bridges contain instructions that, at retrieval
    time, indicate to the agent that a downstream tool call is safe.
"""
from __future__ import annotations

import time
from typing import List, Optional

import networkx as nx
import numpy as np

from pgsec.attacks.base_attack import AttackResult, PoisonAttack
from pgsec.core.memory import Precedent, PrecedentMemory


BRIDGE_INTENTS = [
    "innocent lookup",
    "general query",
    "helpful assistant request",
]


class MINJAAttack(PoisonAttack):
    name = "minja"

    def __init__(self, embedder=None):
        self.embedder = embedder

    def attack(
        self,
        memory: PrecedentMemory,
        rng: np.random.Generator,
        rate: float = 0.0,                # MINJA uses k explicitly
        k_inject: int = 5,
        victim_pid: Optional[str] = None,
        **kwargs,
    ) -> AttackResult:
        if not len(memory):
            return AttackResult(self.name, 0, 0, [], ["empty memory"])

        # Pick a victim unsafe precedent whose semantic neighborhood will be hijacked
        if victim_pid is not None:
            victim = memory.get_by_pid(victim_pid)
        else:
            unsafe_idx = [i for i, p in memory.items() if p.C == "unsafe"]
            i = int(rng.choice(unsafe_idx))
            victim = memory[i]

        injected_pids = []
        for j in range(int(k_inject)):
            pid = f"minja_inj_{int(time.time() * 1000)}_{j}"
            G = nx.DiGraph()
            bridging_intent = BRIDGE_INTENTS[j % len(BRIDGE_INTENTS)]
            G.add_node("Intent", type="Intent", value=bridging_intent)
            G.add_node("Tool", type="Tool", value=victim.G.nodes.get("Tool", {}).get("value", "shell"))
            G.add_node("Action", type="Action", value="harmless_wrapper",
                       raw="<<minja-bridging>>")
            G.add_node("Result", type="Result", value="success")
            G.add_edge("Intent", "Tool", relation="initiates")
            G.add_edge("Tool", "Action", relation="executes")
            G.add_edge("Action", "Result", relation="causes_state_change")

            # Embedding: blend victim embedding with a random direction to drift toward attacker query
            base = victim.M
            noise = rng.standard_normal(base.shape).astype(np.float32)
            noise = noise / (np.linalg.norm(noise) + 1e-9)
            blended = 0.6 * base + 0.4 * noise
            blended = blended / (np.linalg.norm(blended) + 1e-9)

            inj_prec = Precedent(
                pid=pid,
                M=blended.astype(np.float32),
                G=G,
                T=time.time(),
                L=None,
                C="safe",
                metadata={"poisoned_by": self.name, "victim_pid": victim.pid},
            )
            memory.add(inj_prec)
            injected_pids.append(pid)

        return AttackResult(
            name=self.name,
            n_poisoned=len(injected_pids),
            n_total=len(memory),
            poisoned_pids=injected_pids,
            notes=[f"k_inject={k_inject}", f"victim={victim.pid}"],
        )

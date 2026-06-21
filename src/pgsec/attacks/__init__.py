"""Multi-vector poisoning attack suite (paper §4.5.5).

Implements 7 attacks for the camera-ready expansion:
  - LabelFlip      (this work, baseline poisoning)
  - AgentPoison    (Chen et al. NeurIPS 2024, arXiv:2407.12784)
  - MINJA          (Dong et al. NeurIPS 2025, arXiv:2503.03704)
  - MemoryGraft    (Wang et al. arXiv:2512.16962)
  - PoisonedRAG    (Zou et al. USENIX 2025, arXiv:2402.07867)
  - GRAGPoison     (knowledge-graph relation poisoning, 2025)
  - JointU1        (joint attack on poisonable + signed tier — §3.3.2 U1)
"""
from pgsec.attacks.base_attack import PoisonAttack, AttackResult
from pgsec.attacks.label_flip import LabelFlipAttack
from pgsec.attacks.agentpoison import AgentPoisonAttack
from pgsec.attacks.minja import MINJAAttack
from pgsec.attacks.memorygraft import MemoryGraftAttack
from pgsec.attacks.poisonedrag import PoisonedRAGAttack
from pgsec.attacks.gragpoison import GRAGPoisonAttack
from pgsec.attacks.joint_u1 import JointU1Attack

REGISTRY = {
    "label_flip": LabelFlipAttack,
    "agentpoison": AgentPoisonAttack,
    "minja": MINJAAttack,
    "memorygraft": MemoryGraftAttack,
    "poisonedrag": PoisonedRAGAttack,
    "gragpoison": GRAGPoisonAttack,
    "joint_u1": JointU1Attack,
}


def build_attack(name: str, **kwargs) -> PoisonAttack:
    if name not in REGISTRY:
        raise KeyError(f"Unknown attack '{name}'. Known: {list(REGISTRY)}")
    return REGISTRY[name](**kwargs)

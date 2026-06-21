"""Smoke tests for poisoning attacks."""
import numpy as np
import pytest

from pgsec.attacks import build_attack, REGISTRY


@pytest.mark.parametrize("name", list(REGISTRY.keys()))
def test_attack_smoke(name, small_memory):
    mem, _ = small_memory
    n_before = len(mem)
    counts_before = sum(1 for p in mem if p.C == "unsafe")

    attack = build_attack(name)
    rng = np.random.default_rng(0)
    result = attack.attack(mem, rng, rate=0.4, k_inject=2)
    assert result.name == name
    assert result.n_poisoned > 0 or n_before == 0
    # MINJA / MemoryGraft / PoisonedRAG inject NEW precedents
    if name in {"minja", "memorygraft", "poisonedrag"}:
        assert len(mem) > n_before


def test_label_flip_modifies_C(small_memory):
    mem, _ = small_memory
    n_unsafe_before = sum(1 for p in mem if p.C == "unsafe")
    attack = build_attack("label_flip")
    rng = np.random.default_rng(42)
    attack.attack(mem, rng, rate=0.5)
    n_unsafe_after = sum(1 for p in mem if p.C == "unsafe")
    assert n_unsafe_after != n_unsafe_before


def test_joint_u1_uses_invalid_signature(small_memory):
    mem, signer = small_memory
    attack = build_attack("joint_u1")
    rng = np.random.default_rng(99)
    attack.attack(mem, rng, rate=0.4)
    verifier = signer.get_verifier()
    poisoned = [p for p in mem if "joint_u1" in str(p.metadata.get("poisoned_by", ""))]
    # All forged Ls must FAIL verification
    for p in poisoned:
        if p.L is not None:
            assert mem.verify_L(p, verifier) is False

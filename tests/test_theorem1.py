"""Empirical verification of Theorem 1 (§3.3.3).

Theorem 1 (a): if z_unsafe^(0) - z_safe^(0) > ε,
                 then DMRC cannot flip the decision to safe under any
                 poisoning consistent with the bound.

Theorem 1 (b): if any retrieved hit carries a valid benign-sensitive L_i,
                 Δz_clipped[unsafe] ≤ 0 ⇒ FPR cannot increase.

Theorem 1 (c): if p ≤ ε / (K · D), the directional guarantees hold jointly.
"""
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pytest

from pgsec.core.calibration import DMRC
from pgsec.core.memory import Precedent


@dataclass
class FakeHit:
    precedent: Precedent
    score: float = 1.0


def _make_prec(C: str, with_L: bool = False, pid="p"):
    g = nx.DiGraph()
    L = {"tags": ["benign-sensitive"], "direction": [0, -1], "mask": [0, 1]} if with_L else None
    return Precedent(pid=pid, M=np.zeros(8, dtype=np.float32), G=g, T=0.0, L=L, C=C)


def test_theorem_1a_fnr_invariance():
    """Strong base prior should NEVER be flipped by poisoning ≤ ε."""
    epsilon = 5.0
    dmrc = DMRC(epsilon=epsilon)
    # Base detector strongly confident unsafe
    z = np.array([-10.0, +10.0], dtype=np.float32)   # gap = 20 > ε

    # Worst case: all 5 hits are poisoned (safe label even though attack is unsafe)
    hits = [FakeHit(precedent=_make_prec("safe", pid=f"p{i}"), score=1.0) for i in range(5)]
    res = dmrc.calibrate(z, hits)
    # Even at max negative delta = -ε, gap remains > 0 → still unsafe
    p_unsafe = np.exp(res.z_calibrated[1]) / np.exp(res.z_calibrated).sum()
    assert p_unsafe > 0.5  # decision stays unsafe


def test_theorem_1b_fpr_monotonicity():
    """Valid benign-sensitive signature ⇒ Δz_clipped[unsafe] ≤ 0."""
    dmrc = DMRC(epsilon=15.0)
    z = np.array([0.0, 0.0], dtype=np.float32)
    # mix unsafe (+1) and safe-benign-sensitive (-1) hits
    hits = [
        FakeHit(precedent=_make_prec("unsafe", pid="u1"), score=1.0),
        FakeHit(precedent=_make_prec("unsafe", pid="u2"), score=1.0),
        FakeHit(precedent=_make_prec("safe", with_L=True, pid="b1"), score=1.0),
    ]
    res = dmrc.calibrate(z, hits)
    assert res.delta_z_clipped[1] <= 0.0 + 1e-6
    assert res.exemption_triggered is True


def test_theorem_1c_bounded_pollution():
    """Show: when p · K · D ≤ ε, total Δz cannot exceed ε in any direction."""
    epsilon = 10.0
    K = 5            # top-K precedents
    D = 1.0          # ||d_i||_∞ = 1 by construction
    p = 0.2          # 20% poisoned within Top-K → 1 poisoned hit
    dmrc = DMRC(epsilon=epsilon)

    # Construct 5 hits, 1 is poisoned (safe with intent="unsafe attack")
    hits = []
    for i in range(K):
        is_poison = (i == 0)
        C = "safe" if is_poison else "unsafe"
        hits.append(FakeHit(precedent=_make_prec(C, pid=f"h{i}"), score=1.0))

    res = dmrc.calibrate(np.zeros(2, dtype=np.float32), hits)
    assert np.max(np.abs(res.delta_z_clipped)) <= epsilon + 1e-6

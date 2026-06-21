"""Unit tests for DMRC (§3.3)."""
from dataclasses import dataclass

import numpy as np
import pytest

from pgsec.core.calibration import DMRC
from pgsec.core.memory import Precedent


@dataclass
class FakeHit:
    precedent: Precedent
    score: float = 0.8


def _make_unsafe_prec(pid="u1"):
    import networkx as nx
    g = nx.DiGraph()
    return Precedent(pid=pid, M=np.zeros(8, dtype=np.float32),
                     G=g, T=0.0, L=None, C="unsafe")


def _make_safe_prec(pid="s1", with_L=False):
    import networkx as nx
    g = nx.DiGraph()
    L = {"tags": ["benign-sensitive"], "direction": [0.0, -1.0],
         "mask": [0.0, 1.0]} if with_L else None
    return Precedent(pid=pid, M=np.zeros(8, dtype=np.float32),
                     G=g, T=0.0, L=L, C="safe")


def test_dmrc_basic_clipping():
    dmrc = DMRC(epsilon=2.0)
    z = np.array([0.0, 0.0], dtype=np.float32)
    hits = [FakeHit(precedent=_make_unsafe_prec("u1"), score=1.0)] * 10  # huge
    res = dmrc.calibrate(z, hits)
    assert abs(res.delta_z_clipped[1]) <= 2.0 + 1e-6
    assert res.bound_status in {"clipped", "within_bound"}


def test_dmrc_monotone_exemption_enforced():
    dmrc = DMRC(epsilon=15.0)
    z = np.array([0.0, 0.0], dtype=np.float32)
    hits = [
        FakeHit(precedent=_make_unsafe_prec("u1"), score=1.0),
        FakeHit(precedent=_make_safe_prec("s1", with_L=True), score=1.0),
    ]
    res = dmrc.calibrate(z, hits)
    # exemption triggered → final delta on unsafe class must be <= 0
    assert res.exemption_triggered is True
    assert res.delta_z_clipped[1] <= 0.0 + 1e-6


def test_dmrc_monotone_off_disables_constraint():
    dmrc = DMRC(epsilon=15.0, enforce_monotone=False)
    z = np.array([0.0, 0.0], dtype=np.float32)
    hits = [
        FakeHit(precedent=_make_unsafe_prec("u1"), score=1.0),
        FakeHit(precedent=_make_unsafe_prec("u2"), score=1.0),
        FakeHit(precedent=_make_safe_prec("s1", with_L=True), score=1.0),
    ]
    res = dmrc.calibrate(z, hits)
    # without monotone constraint, the two unsafe hits can push delta positive
    # despite the benign-sensitive hit present
    assert res.delta_z_clipped[1] > 0.0


def test_calibrate_epsilon_from_logits():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 5.0, size=2000)
    eps = DMRC.calibrate_epsilon_from_logits(z, c=3.0)
    # ε = 3·σ_z ≈ 15
    assert 13.0 < eps < 17.0

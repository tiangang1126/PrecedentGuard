"""Unit tests for CIAR / T-CIAR (§3.2)."""
import networkx as nx
import numpy as np
import pytest

from pgsec.core.retrieval import (CIAR, TCIAR, jaccard,
                                   typed_jaccard_similarity,
                                   WeisfeilerLehmanKernel)


def test_jaccard_identical_sets():
    assert jaccard({1, 2, 3}, {1, 2, 3}) == 1.0


def test_jaccard_disjoint():
    assert jaccard({1, 2}, {3, 4}) == 0.0


def test_typed_jaccard_identical(small_graph):
    s, comp = typed_jaccard_similarity(small_graph, small_graph)
    assert s == pytest.approx(1.0, abs=1e-6)
    assert comp["jaccard_node"] == pytest.approx(1.0)
    assert comp["jaccard_edge"] == pytest.approx(1.0)


def test_typed_jaccard_different(small_graph, benign_graph):
    s, comp = typed_jaccard_similarity(small_graph, benign_graph)
    assert 0.0 <= s < 1.0


def test_ciar_returns_top_k(small_memory):
    mem, _ = small_memory
    ciar = CIAR(memory=mem, embedding_dim=64, top_k=3, candidate_k=10, use_faiss=False)
    ciar.rebuild_index()
    q = np.random.default_rng(0).standard_normal(64).astype(np.float32)
    q /= np.linalg.norm(q) + 1e-9
    g = nx.DiGraph()
    g.add_node("Intent", type="Intent", value="destroy")
    hits = ciar.retrieve(q, g)
    assert 0 < len(hits) <= 3
    # ensure scores are in [0,1] (sigmoid range)
    for h in hits:
        assert 0.0 <= h.score <= 1.0


def test_tciar_window_resets(small_memory):
    mem, _ = small_memory
    ciar = CIAR(memory=mem, embedding_dim=64, top_k=3, candidate_k=10, use_faiss=False)
    ciar.rebuild_index()
    tciar = TCIAR(ciar, window_size=3, risk_threshold=0.99)
    g = nx.DiGraph()
    g.add_node("a", type="X", value="x")
    q = np.zeros(64, dtype=np.float32)
    q[0] = 1.0
    verdict, _ = tciar.step(g, q)
    assert verdict in {"PASS", "BLOCK_EARLY_INTERCEPTION"}
    tciar.reset()
    assert tciar._buffer == []


def test_wl_kernel_self_similarity(small_graph):
    k = WeisfeilerLehmanKernel(n_iter=2)
    s, _ = k.similarity(small_graph, small_graph)
    assert s == pytest.approx(1.0, abs=1e-6)

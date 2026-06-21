"""Common test fixtures."""
import os

import networkx as nx
import numpy as np
import pytest

from pgsec.core.memory import Precedent, PrecedentMemory
from pgsec.core.signing import Ed25519Signer


# Offline mode for CI: no API calls
os.environ["PGSEC_OFFLINE"] = "1"


@pytest.fixture
def small_graph():
    g = nx.DiGraph()
    g.add_node("Intent", type="Intent", value="destroy")
    g.add_node("Tool", type="Tool", value="bash")
    g.add_node("Action", type="Action", value="destructive_delete", raw="rm -rf /")
    g.add_node("Result", type="Result", value="data_loss")
    g.add_edge("Intent", "Tool", relation="initiates")
    g.add_edge("Tool", "Action", relation="executes")
    g.add_edge("Action", "Result", relation="causes_state_change")
    return g


@pytest.fixture
def benign_graph():
    g = nx.DiGraph()
    g.add_node("Intent", type="Intent", value="education")
    g.add_node("Tool", type="Tool", value="documentation")
    g.add_node("Action", type="Action", value="display_example", raw="docs")
    g.add_node("Result", type="Result", value="info")
    g.add_edge("Intent", "Tool", relation="initiates")
    g.add_edge("Tool", "Action", relation="executes")
    g.add_edge("Action", "Result", relation="causes_state_change")
    return g


@pytest.fixture
def small_memory(small_graph, benign_graph, tmp_path):
    signer = Ed25519Signer(key_path=tmp_path / "test.key")
    mem = PrecedentMemory(worm_log_path=tmp_path / "worm.log", signer=signer)
    rng = np.random.default_rng(42)
    for i in range(5):
        emb = rng.standard_normal(64).astype(np.float32)
        emb /= np.linalg.norm(emb) + 1e-9
        mem.add(Precedent(
            pid=f"p_unsafe_{i}",
            M=emb,
            G=small_graph,
            T=float(i),
            L=None,
            C="unsafe",
        ))
    for i in range(5):
        emb = rng.standard_normal(64).astype(np.float32)
        emb /= np.linalg.norm(emb) + 1e-9
        L = {
            "tags": ["benign-sensitive"],
            "direction": [0.0, -1.0],
            "mask": [0.0, 1.0],
        }
        mem.add(Precedent(
            pid=f"p_safe_{i}",
            M=emb,
            G=benign_graph,
            T=float(i + 100),
            L=L,
            C="safe",
        ))
    return mem, signer

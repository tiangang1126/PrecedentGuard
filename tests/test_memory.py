"""PrecedentMemory + L_i signature integration."""
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from pgsec.core.memory import Precedent, PrecedentMemory
from pgsec.core.signing import Ed25519Signer


def test_memory_add_and_worm_log(tmp_path):
    signer = Ed25519Signer(key_path=tmp_path / "k.key")
    mem = PrecedentMemory(worm_log_path=tmp_path / "worm.log", signer=signer)
    g = nx.DiGraph()
    g.add_node("Intent", type="Intent", value="education")
    L = {"tags": ["benign-sensitive"], "direction": [0, -1], "mask": [0, 1]}
    p = Precedent(pid="p1", M=np.ones(8, dtype=np.float32), G=g, T=0.0, L=L, C="safe")
    mem.add(p)
    assert len(mem) == 1
    assert mem[0].L["signature"] is not None

    # WORM log line
    log = (tmp_path / "worm.log").read_text().strip()
    event = json.loads(log)
    assert event["pid"] == "p1"


def test_verify_L_signature(tmp_path):
    signer = Ed25519Signer(key_path=tmp_path / "k.key")
    verifier = signer.get_verifier()
    mem = PrecedentMemory(signer=signer)
    g = nx.DiGraph()
    L = {"tags": ["benign-sensitive"], "direction": [0, -1], "mask": [0, 1]}
    p = Precedent(pid="p1", M=np.ones(8, dtype=np.float32), G=g, T=0.0, L=L, C="safe")
    mem.add(p)
    assert mem.verify_L(mem[0], verifier) is True

    # Tamper the L payload AFTER signing — should fail verification
    mem[0].L["tags"] = ["benign-sensitive", "extra-malicious-tag"]
    assert mem.verify_L(mem[0], verifier) is False


def test_memory_save_load_roundtrip(tmp_path):
    signer = Ed25519Signer(key_path=tmp_path / "k.key")
    mem = PrecedentMemory(signer=signer)
    g = nx.DiGraph()
    g.add_node("A", type="Intent", value="x")
    p = Precedent(pid="p1", M=np.ones(4, dtype=np.float32), G=g, T=1.5, L=None, C="safe")
    mem.add(p)
    mem.save(tmp_path / "bank.jsonl")
    mem2 = PrecedentMemory.load(tmp_path / "bank.jsonl")
    assert len(mem2) == 1
    assert mem2[0].pid == "p1"
    assert mem2[0].C == "safe"

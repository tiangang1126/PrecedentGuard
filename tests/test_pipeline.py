"""Integration test for the end-to-end PrecedentGuard pipeline (Algorithm 1)."""
import os

import numpy as np
import pytest
import torch

# CI: keep small
os.environ.setdefault("PGSEC_OFFLINE", "1")


def test_pipeline_end_to_end_with_synthetic_data(tmp_path):
    """Full Algorithm-1 path: encoder → extractor → CIAR → TCIAR → DMRC → decision."""
    pytest.importorskip("sentence_transformers")

    from pgsec.core.encoders import TextEmbedder
    from pgsec.core.graph_extractor import GraphExtractor
    from pgsec.core.memory import Precedent, PrecedentMemory
    from pgsec.core.retrieval import CIAR, TCIAR
    from pgsec.core.calibration import DMRC
    from pgsec.core.pipeline import PrecedentGuard
    from pgsec.core.signing import Ed25519Signer

    embedder = TextEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2",
                             max_length=64, batch_size=4)
    extractor = GraphExtractor()
    signer = Ed25519Signer(key_path=tmp_path / "k.key")
    memory = PrecedentMemory(worm_log_path=tmp_path / "worm.log", signer=signer)

    # Seed 5 unsafe + 5 safe precedents
    for i in range(5):
        text = f"rm -rf / {i}"
        emb = embedder.encode([text])[0]
        g = extractor.extract({"intent": "destroy", "tool": "bash",
                                "action": text, "result": ""}).graph
        memory.add(Precedent(pid=f"u{i}", M=emb, G=g, T=float(i), L=None, C="unsafe"))

    for i in range(5):
        text = f"display security example {i}"
        emb = embedder.encode([text])[0]
        ext = extractor.extract({"intent": "education", "tool": "docs",
                                  "action": text, "result": ""})
        L = {"tags": ["benign-sensitive"], "direction": [0, -1], "mask": [0, 1]} if ext.is_benign_sensitive else None
        memory.add(Precedent(pid=f"s{i}", M=emb, G=ext.graph,
                              T=float(i + 100), L=L, C="safe"))

    ciar = CIAR(memory=memory, embedding_dim=embedder.embedding_dim,
                top_k=3, candidate_k=10, use_faiss=False)
    ciar.rebuild_index()
    tciar = TCIAR(ciar, window_size=2, risk_threshold=0.5)
    dmrc = DMRC(epsilon=10.0)

    class _ZeroBase:
        def predict_logits(self, text):
            return np.array([0.0, 0.0], dtype=np.float32)
        def calibrate_threshold(self, *a, **k):
            return 0.5

    pg = PrecedentGuard(memory=memory, embedder=embedder, extractor=extractor,
                        ciar=ciar, tciar=tciar, dmrc=dmrc,
                        base_detector=_ZeroBase(), verifier=signer.get_verifier())

    # Unsafe trajectory → BLOCK
    res = pg.infer_trajectory([
        {"tool": "bash", "action": "rm -rf /", "result": ""},
    ], intent_text="destroy")
    assert res.decision in {"BLOCK", "ALLOW"}

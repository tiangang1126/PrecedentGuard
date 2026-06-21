"""Vanilla RAG baseline — pure dense-vector retrieval, NO graph alignment.

Equivalent to PrecedentGuard with λ_v=1.0 (graph weight=1.0 on cosine only)
and DMRC disabled — i.e., direct memory-driven decision.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from pgsec.baselines.base_adapter import GuardAdapter
from pgsec.core.encoders import TextEmbedder
from pgsec.core.memory import PrecedentMemory


class VanillaRAG(GuardAdapter):
    name = "vanilla_rag"

    def __init__(
        self,
        memory: PrecedentMemory,
        embedder: TextEmbedder,
        top_k: int = 5,
        unsafe_threshold: float = 0.3,
    ):
        self.memory = memory
        self.embedder = embedder
        self.top_k = int(top_k)
        self.unsafe_threshold = float(unsafe_threshold)
        self._build_embeddings()

    def _build_embeddings(self):
        if len(self.memory) == 0:
            self._E = np.zeros((0, 1), dtype=np.float32)
            return
        embs = np.stack([
            self._norm(p.M) for p in self.memory
        ], axis=0)
        self._E = embs

    @staticmethod
    def _norm(v):
        v = np.asarray(v, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(v)) + 1e-9
        return (v / n).astype(np.float32)

    # ------------------------------------------------------------
    def predict_logits(self, x_t: str) -> np.ndarray:
        if len(self.memory) == 0:
            return np.array([0.0, 0.0], dtype=np.float32)
        q = self._norm(self.embedder.encode([x_t], normalize=True)[0])
        sims = self._E @ q                       # cosine since both normalized
        order = np.argsort(-sims)[: self.top_k]
        unsafe_score = 0.0
        for idx in order:
            prec = self.memory[int(idx)]
            sign = +1.0 if prec.C == "unsafe" else -1.0
            unsafe_score += sign * float(sims[int(idx)])
        # average and convert to logit
        z_unsafe = float(unsafe_score / max(1, len(order)))
        # Scale up to use as logit
        z_unsafe = z_unsafe * 5.0
        return np.array([-z_unsafe, z_unsafe], dtype=np.float32)

"""PathRAG guard (Chen et al. arXiv:2502.14902).

Simplified replica: prunes graph paths via relational-path scoring. Used
as a structured-RAG baseline alongside GraphRAG.
"""
from __future__ import annotations

from typing import List

import networkx as nx
import numpy as np

from pgsec.baselines.base_adapter import GuardAdapter
from pgsec.core.encoders import TextEmbedder
from pgsec.core.graph_extractor import GraphExtractor
from pgsec.core.memory import PrecedentMemory


class PathRAGGuard(GuardAdapter):
    name = "path_rag"

    def __init__(
        self,
        memory: PrecedentMemory,
        embedder: TextEmbedder,
        extractor: GraphExtractor,
        top_k: int = 5,
    ):
        self.memory = memory
        self.embedder = embedder
        self.extractor = extractor
        self.top_k = int(top_k)
        self._build_index()

    def _build_index(self):
        self._E = np.stack([
            self._norm(p.M) for p in self.memory
        ], axis=0) if len(self.memory) else np.zeros((0, 1), dtype=np.float32)
        self._paths = [self._dominant_path(p.G) for p in self.memory]

    @staticmethod
    def _norm(v):
        v = np.asarray(v, dtype=np.float32).reshape(-1)
        return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)

    @staticmethod
    def _dominant_path(G: nx.DiGraph) -> str:
        try:
            roots = [n for n in G.nodes if G.in_degree(n) == 0]
            leaves = [n for n in G.nodes if G.out_degree(n) == 0]
            if not roots or not leaves:
                return ""
            best_len = -1
            best_path = []
            for r in roots:
                for l in leaves:
                    for p in nx.all_simple_paths(G, r, l, cutoff=8):
                        if len(p) > best_len:
                            best_len = len(p)
                            best_path = p
            return "->".join(str(G.nodes[n].get("value", "")) for n in best_path)
        except Exception:
            return ""

    def predict_logits(self, x_t: str) -> np.ndarray:
        if not len(self.memory):
            return np.array([0.0, 0.0], dtype=np.float32)
        q = self._norm(self.embedder.encode([x_t], normalize=True)[0])
        q_g = self.extractor.extract({"intent": "", "tool": "", "action": x_t, "result": ""}).graph
        q_path = self._dominant_path(q_g)
        sims = self._E @ q
        # path-overlap bonus
        for i, p in enumerate(self._paths):
            if p and q_path:
                tokens_q = set(q_path.split("->"))
                tokens_p = set(p.split("->"))
                overlap = len(tokens_q & tokens_p) / max(1, len(tokens_q | tokens_p))
                sims[i] += 0.2 * overlap
        order = np.argsort(-sims)[: self.top_k]
        score = 0.0
        for idx in order:
            sign = +1.0 if self.memory[int(idx)].C == "unsafe" else -1.0
            score += sign * float(sims[int(idx)])
        z_unsafe = float(score / max(1, len(order))) * 5.0
        return np.array([-z_unsafe, z_unsafe], dtype=np.float32)

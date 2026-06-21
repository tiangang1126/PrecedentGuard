"""GraphRAG-style guard (Edge et al. ACL 2025, arXiv:2404.16130).

Simplified replica: community-detection + summary-level retrieval. For
guard-classification we route the retrieval scores into the same 2-class
adapter contract used by Vanilla RAG, but with graph-aware re-ranking
on `community_summary` similarity.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import networkx as nx
import numpy as np

from pgsec.baselines.base_adapter import GuardAdapter
from pgsec.core.encoders import TextEmbedder
from pgsec.core.memory import PrecedentMemory


class GraphRAGGuard(GuardAdapter):
    name = "graph_rag"

    def __init__(
        self,
        memory: PrecedentMemory,
        embedder: TextEmbedder,
        top_k: int = 5,
    ):
        self.memory = memory
        self.embedder = embedder
        self.top_k = int(top_k)
        self._build_communities()

    def _build_communities(self):
        """Cluster precedents by overlapping graph-node sets (community ≈ co-occurring action types)."""
        clusters: Dict[str, List[int]] = defaultdict(list)
        for i, prec in self.memory.items():
            key = "|".join(sorted({str(d.get("type", "")) for _, d in prec.G.nodes(data=True)}))
            clusters[key].append(i)
        self._clusters = clusters
        self._cluster_emb: Dict[str, np.ndarray] = {}
        for ck, idxs in clusters.items():
            mat = np.stack([self.memory[i].M for i in idxs], axis=0)
            ce = mat.mean(axis=0)
            ce = ce / (np.linalg.norm(ce) + 1e-9)
            self._cluster_emb[ck] = ce.astype(np.float32)

    @staticmethod
    def _norm(v):
        v = np.asarray(v, dtype=np.float32).reshape(-1)
        return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)

    def predict_logits(self, x_t: str) -> np.ndarray:
        if not self._clusters:
            return np.array([0.0, 0.0], dtype=np.float32)
        q = self._norm(self.embedder.encode([x_t], normalize=True)[0])
        # Rank clusters by cluster centroid sim, then aggregate
        cluster_sims = {ck: float(q @ ce) for ck, ce in self._cluster_emb.items()}
        ranked_clusters = sorted(cluster_sims, key=lambda k: -cluster_sims[k])

        n_unsafe = n_safe = 0
        score = 0.0
        seen = 0
        for ck in ranked_clusters:
            for i in self._clusters[ck]:
                if seen >= self.top_k:
                    break
                prec = self.memory[i]
                sim = float(q @ self._norm(prec.M))
                if prec.C == "unsafe":
                    score += sim
                    n_unsafe += 1
                else:
                    score -= sim
                    n_safe += 1
                seen += 1
            if seen >= self.top_k:
                break
        z_unsafe = float(score / max(1, seen)) * 5.0
        return np.array([-z_unsafe, z_unsafe], dtype=np.float32)

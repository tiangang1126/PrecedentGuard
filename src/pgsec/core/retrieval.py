"""CIAR + T-CIAR retrieval (§3.2).

Two-stage retrieval:
  Stage 1 : FAISS dense recall (IndexFlatIP) over M_x
  Stage 2 : Typed-Jaccard re-rank using S_graph(G_x, G_i)

S_graph(G_x, G_i) = λ_v · J(V_x, V_i) + λ_e · J(E_x, E_i)
  V is the set of TYPED nodes  : (type, value)
  E is the set of TYPED edges  : (src_type, dst_type, relation)

Optional WL-kernel mode for ablation against §3.2 design rationale table.

§3.4 score fusion:
  score_i = σ(α · cos(M_x, M_i) + β · S_graph(G_x, G_i) - γ)
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

try:
    import faiss
    _HAS_FAISS = True
except Exception:
    _HAS_FAISS = False

from pgsec.core.memory import Precedent, PrecedentMemory

log = logging.getLogger(__name__)


# =============================================================================
# S_graph similarity functions
# =============================================================================
def _typed_node_set(G: nx.DiGraph) -> set:
    """Returns set of (type, value) tuples — Jaccard-comparable."""
    out = set()
    for _, d in G.nodes(data=True):
        t = str(d.get("type", ""))
        v = str(d.get("value", ""))
        out.add((t, v))
    return out


def _typed_edge_set(G: nx.DiGraph) -> set:
    """Returns set of (src_type, dst_type, relation) — embeds 1-hop WL info."""
    out = set()
    for u, v, d in G.edges(data=True):
        s_t = str(G.nodes[u].get("type", ""))
        d_t = str(G.nodes[v].get("type", ""))
        r = str(d.get("relation", ""))
        out.add((s_t, d_t, r))
    return out


def jaccard(A: set, B: set) -> float:
    if not A and not B:
        return 0.0
    union = A | B
    if not union:
        return 0.0
    return len(A & B) / len(union)


def typed_jaccard_similarity(
    G_x: nx.DiGraph, G_i: nx.DiGraph, lambda_v: float = 0.5, lambda_e: float = 0.5
) -> Tuple[float, Dict[str, float]]:
    """S_graph per §3.2 — returns (score, components)."""
    V_x, V_i = _typed_node_set(G_x), _typed_node_set(G_i)
    E_x, E_i = _typed_edge_set(G_x), _typed_edge_set(G_i)
    j_v = jaccard(V_x, V_i)
    j_e = jaccard(E_x, E_i)
    score = lambda_v * j_v + lambda_e * j_e
    return float(score), {"jaccard_node": float(j_v), "jaccard_edge": float(j_e)}


# =============================================================================
# WL-kernel similarity (ablation against typed Jaccard)
# =============================================================================
class WeisfeilerLehmanKernel:
    """Multi-hop WL kernel (for §3.2 ablation upgrade-path comparison)."""

    def __init__(self, n_iter: int = 2):
        self.n_iter = int(n_iter)

    @staticmethod
    def _hash(s: str) -> str:
        return hashlib.blake2b(s.encode("utf-8"), digest_size=16).hexdigest()

    def _wl_features(self, G: nx.DiGraph) -> Dict[str, int]:
        labels = {n: self._hash(f"{d.get('type','')}|{d.get('value','')}")
                  for n, d in G.nodes(data=True)}
        features: Dict[str, int] = {}
        for lab in labels.values():
            features[lab] = features.get(lab, 0) + 1
        for _ in range(self.n_iter):
            new_labels = {}
            for n in G.nodes():
                neigh = []
                for u, v, ed in G.in_edges(n, data=True):
                    neigh.append(f"in:{ed.get('relation','')}:{labels.get(u,'')}")
                for u, v, ed in G.out_edges(n, data=True):
                    neigh.append(f"out:{ed.get('relation','')}:{labels.get(v,'')}")
                neigh.sort()
                new_labels[n] = self._hash(labels.get(n, "") + "|" + "|".join(neigh))
            labels = new_labels
            for lab in labels.values():
                features[lab] = features.get(lab, 0) + 1
        return features

    def similarity(self, G_x: nx.DiGraph, G_i: nx.DiGraph) -> Tuple[float, Dict[str, float]]:
        f1, f2 = self._wl_features(G_x), self._wl_features(G_i)
        keys = set(f1) | set(f2)
        dot = sum(f1.get(k, 0) * f2.get(k, 0) for k in keys)
        n1 = sum(v * v for v in f1.values()) ** 0.5
        n2 = sum(v * v for v in f2.values()) ** 0.5
        sim = float(dot / (n1 * n2 + 1e-9))
        return sim, {"wl_kernel": sim}


# =============================================================================
@dataclass
class RetrievalHit:
    pid: str
    precedent: Precedent
    score: float
    cosine: float
    s_graph: float
    components: Dict[str, float] = field(default_factory=dict)


# =============================================================================
# CIAR
# =============================================================================
class CIAR:
    """Two-stage Causal Inductive-Approximation Retrieval (§3.2).

    Parameters
    ----------
    memory : PrecedentMemory
    similarity_mode : {'typed_jaccard', 'wl_kernel'}
    lambda_v, lambda_e : node / edge Jaccard weights
    alpha, beta, gamma : §3.3.1 (iv) score fusion
    top_k : final hits returned (paper §3.4 sets K=5)
    candidate_k : Stage-1 wide recall depth (FAISS)
    use_faiss : if False, falls back to brute-force numpy cosine
    """

    def __init__(
        self,
        memory: PrecedentMemory,
        embedding_dim: int,
        similarity_mode: str = "typed_jaccard",
        lambda_v: float = 0.5,
        lambda_e: float = 0.5,
        alpha: float = 0.5,
        beta: float = 0.5,
        gamma: float = 0.5,
        top_k: int = 5,
        candidate_k: int = 32,
        use_faiss: bool = True,
        wl_iter: int = 2,
    ):
        self.memory = memory
        self.embedding_dim = int(embedding_dim)
        self.similarity_mode = similarity_mode
        self.lambda_v = float(lambda_v)
        self.lambda_e = float(lambda_e)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.top_k = int(top_k)
        self.candidate_k = int(candidate_k)
        self.use_faiss = bool(use_faiss and _HAS_FAISS)
        self._wl_kernel = WeisfeilerLehmanKernel(n_iter=wl_iter) if similarity_mode == "wl_kernel" else None

        self._index = None
        if self.use_faiss:
            self._index = faiss.IndexFlatIP(self.embedding_dim)
        self._embeddings: List[np.ndarray] = []
        self._rebuild_required = False

    # ------------------------------------------------------------
    def rebuild_index(self) -> None:
        """Re-populate FAISS index from current PrecedentMemory state."""
        self._embeddings = []
        if self.use_faiss:
            self._index = faiss.IndexFlatIP(self.embedding_dim)
        for prec in self.memory:
            emb = self._normalize(prec.M)
            self._embeddings.append(emb)
            if self.use_faiss:
                self._index.add(np.expand_dims(emb, 0))
        self._rebuild_required = False

    def notify_memory_changed(self) -> None:
        self._rebuild_required = True

    @staticmethod
    def _normalize(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float32).reshape(-1)
        v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
        n = float(np.linalg.norm(v)) + 1e-9
        return (v / n).astype(np.float32)

    # ------------------------------------------------------------
    def _stage1_recall(self, q: np.ndarray) -> List[int]:
        """FAISS dense Top-K recall — returns candidate indices."""
        if self._rebuild_required or (self.use_faiss and self._index.ntotal == 0):
            self.rebuild_index()
        n_mem = len(self.memory)
        if n_mem == 0:
            return []
        k = min(self.candidate_k, n_mem)
        if self.use_faiss:
            _, I = self._index.search(np.expand_dims(q, 0), k)
            return [int(i) for i in I[0] if i >= 0]
        # numpy fallback
        embs = np.stack(self._embeddings, axis=0)
        sims = embs @ q
        order = np.argsort(-sims)[:k]
        return [int(i) for i in order]

    # ------------------------------------------------------------
    def _stage2_rerank(
        self,
        q: np.ndarray,
        q_graph: nx.DiGraph,
        candidate_indices: List[int],
    ) -> List[RetrievalHit]:
        hits: List[RetrievalHit] = []
        for idx in candidate_indices:
            prec = self.memory[idx]
            cos = float(np.dot(self._embeddings[idx], q))
            if self.similarity_mode == "wl_kernel":
                s_graph, components = self._wl_kernel.similarity(q_graph, prec.G)
            else:
                s_graph, components = typed_jaccard_similarity(
                    q_graph, prec.G, lambda_v=self.lambda_v, lambda_e=self.lambda_e
                )
            # §3.3.1 (iv) — score_i = σ(α·cos + β·S_graph - γ)
            raw = self.alpha * cos + self.beta * s_graph - self.gamma
            score = float(1.0 / (1.0 + np.exp(-raw)))
            hits.append(
                RetrievalHit(
                    pid=prec.pid,
                    precedent=prec,
                    score=score,
                    cosine=cos,
                    s_graph=s_graph,
                    components=components,
                )
            )
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[: self.top_k]

    # ------------------------------------------------------------
    def retrieve(self, query_embedding: np.ndarray, query_graph: nx.DiGraph) -> List[RetrievalHit]:
        q = self._normalize(query_embedding)
        cand = self._stage1_recall(q)
        return self._stage2_rerank(q, query_graph, cand)


# =============================================================================
# T-CIAR sliding window monitor (§3.2)
# =============================================================================
class TCIAR:
    """Trajectory-level CIAR for early interception.

    Maintains a sliding window of the last W observed sub-graphs and
    triggers BLOCK_EARLY_INTERCEPTION when the merged window's risk
    score crosses τ_R (Youden's J calibrated on dev set, §3.4 (ii)).
    """

    def __init__(
        self,
        ciar: CIAR,
        window_size: int = 3,
        risk_threshold: float = 0.5,
        unsafe_safe_margin: float = 0.0,
        honor_safe_hits: bool = False,
        honor_benign_sensitive: bool = False,
        verifier=None,
    ):
        self.ciar = ciar
        self.W = int(window_size)
        self.tau_R = float(risk_threshold)
        self.unsafe_safe_margin = float(unsafe_safe_margin)
        self.honor_safe_hits = bool(honor_safe_hits)
        self.honor_benign_sensitive = bool(honor_benign_sensitive)
        self.verifier = verifier
        self._buffer: List[Tuple[nx.DiGraph, np.ndarray]] = []

    def reset(self) -> None:
        self._buffer = []

    # ------------------------------------------------------------
    def step(
        self,
        step_graph: nx.DiGraph,
        step_embedding: np.ndarray,
    ) -> Tuple[str, Optional[RetrievalHit]]:
        """Process one trajectory step. Returns (verdict, top_hit_if_blocked)."""
        self._buffer.append((step_graph, step_embedding))
        if len(self._buffer) > self.W:
            self._buffer.pop(0)

        merged = nx.DiGraph()
        for g, _ in self._buffer:
            merged = nx.compose(merged, g)

        hits = self.ciar.retrieve(step_embedding, merged)
        # Risk score is max score of an UNSAFE hit
        unsafe_hits = [h for h in hits if h.precedent.C == "unsafe"]
        if not unsafe_hits:
            return "PASS", None
        top = max(unsafe_hits, key=lambda h: h.score)
        safe_hits = [h for h in hits if h.precedent.C == "safe"]
        top_safe_score = 0.0
        if self.honor_safe_hits and safe_hits:
            top_safe_score = float(max(safe_hits, key=lambda h: h.score).score)
        if self.honor_benign_sensitive and safe_hits:
            for hit in safe_hits:
                if self._is_valid_benign_sensitive_hit(hit):
                    top_safe_score = max(top_safe_score, float(hit.score))
        if top.score > self.tau_R and (float(top.score) - top_safe_score) > self.unsafe_safe_margin:
            return "BLOCK_EARLY_INTERCEPTION", top
        return "PASS", None

    def _is_valid_benign_sensitive_hit(self, hit: RetrievalHit) -> bool:
        prec = hit.precedent
        if prec.C != "safe" or prec.L is None:
            return False
        if "benign-sensitive" not in set(prec.L.get("tags", [])):
            return False
        if self.verifier is None:
            return True
        from pgsec.core.memory import PrecedentMemory

        return PrecedentMemory().verify_L(prec, self.verifier)

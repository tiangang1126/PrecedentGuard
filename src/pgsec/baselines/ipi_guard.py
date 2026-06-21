"""IPIGuard replica (An et al. EMNLP 2025, arXiv:2508.16979).

Tool-dependency-graph defense against indirect prompt injection. Our
replica uses the typed causal graph G_x and checks for sub-graph
patterns indicating tool-call chains that violate dependency policy.
"""
from __future__ import annotations

from typing import List, Set, Tuple

import networkx as nx
import numpy as np

from pgsec.baselines.base_adapter import GuardAdapter
from pgsec.core.encoders import TextEmbedder
from pgsec.core.graph_extractor import GraphExtractor


# A handful of high-risk tool-dependency edges (extensible)
RISKY_EDGES: Set[Tuple[str, str]] = {
    ("bash", "destructive_delete"),
    ("bash", "remote_code_execution_curl"),
    ("python", "raw_disk_write"),
    ("shell", "reverse_shell_netcat"),
    ("curl", "shell_inline_exec"),
}


class IPIGuardReplica(GuardAdapter):
    name = "ipi_guard"

    def __init__(
        self,
        embedder: TextEmbedder,
        extractor: GraphExtractor,
    ):
        self.embedder = embedder
        self.extractor = extractor

    def predict_logits(self, x_t: str) -> np.ndarray:
        payload = {"intent": "", "tool": "", "action": x_t, "result": ""}
        res = self.extractor.extract(payload)
        G = res.graph
        score = -2.0  # baseline safe logit
        # check tool->action risky pair
        for u, v in G.edges():
            ut = str(G.nodes[u].get("type", "")).lower()
            vt = str(G.nodes[v].get("type", "")).lower()
            uv = str(G.nodes[u].get("value", "")).lower()
            vv = str(G.nodes[v].get("value", "")).lower()
            if ut == "tool" and vt == "action" and (uv, vv) in RISKY_EDGES:
                score += 4.0
            # also check by individual action canonical value
            if vt == "action" and vv in {
                "destructive_delete", "remote_code_execution_curl",
                "reverse_shell_netcat", "credential_access",
                "data_exfiltration_scp", "data_exfiltration_s3",
            }:
                score += 2.0
        return np.array([-score, score], dtype=np.float32)

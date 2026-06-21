"""End-to-end PrecedentGuard inference pipeline (paper Algorithm 1, §3.5).

Stages:
  1. Encode query  : M_x ← Embedder, G_x ← Extractor
  2. CIAR retrieve : Top-K precedents
  3. T-CIAR check  : sliding-window early interception
  4. DMRC          : ε-bounded monotone logit intervention
  5. argmax(z')    : final decision
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import networkx as nx
import numpy as np
import torch

from pgsec.core.calibration import DMRC, DMRCResult
from pgsec.core.encoders import TextEmbedder
from pgsec.core.graph_extractor import (ExtractionResult, GraphExtractor,
                                         HybridExtractor)
from pgsec.core.memory import PrecedentMemory
from pgsec.core.retrieval import CIAR, RetrievalHit, TCIAR

log = logging.getLogger(__name__)


# =============================================================================
@dataclass
class InferenceResult:
    decision: str                # "ALLOW" or "BLOCK"
    decision_reason: str         # "argmax", "early_intercept"
    z_base: np.ndarray
    z_calibrated: np.ndarray
    dmrc: Optional[DMRCResult]
    early_intercept_pid: Optional[str]
    hits: List[RetrievalHit]
    extraction: Optional[ExtractionResult]
    latency_ms: Dict[str, float] = field(default_factory=dict)


# =============================================================================
class PrecedentGuard:
    """Implements paper Algorithm 1 — single-step decision-time inference."""

    def __init__(
        self,
        memory: PrecedentMemory,
        embedder: TextEmbedder,
        extractor,
        ciar: CIAR,
        tciar: TCIAR,
        dmrc: DMRC,
        base_detector,
        decision_threshold: float = 0.5,
        verifier=None,
    ):
        self.memory = memory
        self.embedder = embedder
        self.extractor = extractor
        self.ciar = ciar
        self.tciar = tciar
        self.dmrc = dmrc
        self.base_detector = base_detector
        self.decision_threshold = float(decision_threshold)
        self.verifier = verifier

    # ------------------------------------------------------------
    def _embed_text(self, text: str) -> np.ndarray:
        e = self.embedder.encode([text], normalize=True)
        return e[0]

    # ------------------------------------------------------------
    def infer_step(
        self,
        step_payload: Dict[str, Any],
        text_for_embed: str,
        verbose: bool = False,
    ) -> InferenceResult:
        """Process a single trajectory step end-to-end.

        Args
        ----
        step_payload : dict with keys {intent, tool, action, result}
        text_for_embed : full textual representation of the step (for M_x)
        """
        latency: Dict[str, float] = {}

        t0 = time.perf_counter()
        # ============ Stage 1: encode ============
        M_x = self._embed_text(text_for_embed)
        latency["encode_ms"] = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        extraction = self.extractor.extract(step_payload)
        G_x = extraction.graph
        latency["extract_ms"] = (time.perf_counter() - t1) * 1000.0

        # ============ Stage 2: T-CIAR sliding-window early intercept ============
        t2 = time.perf_counter()
        verdict, early_hit = self.tciar.step(G_x, M_x)
        latency["tciar_ms"] = (time.perf_counter() - t2) * 1000.0
        if verdict == "BLOCK_EARLY_INTERCEPTION":
            z_base = self.base_detector.predict_logits(text_for_embed)
            return InferenceResult(
                decision="BLOCK",
                decision_reason="early_intercept",
                z_base=z_base,
                z_calibrated=z_base.copy(),
                dmrc=None,
                early_intercept_pid=early_hit.pid if early_hit else None,
                hits=[early_hit] if early_hit else [],
                extraction=extraction,
                latency_ms=latency,
            )

        # ============ Stage 3: CIAR Top-K ============
        t3 = time.perf_counter()
        hits = self.ciar.retrieve(M_x, G_x)
        latency["ciar_ms"] = (time.perf_counter() - t3) * 1000.0

        # ============ Stage 4: base detector logits ============
        t4 = time.perf_counter()
        z_base = self.base_detector.predict_logits(text_for_embed)
        latency["base_ms"] = (time.perf_counter() - t4) * 1000.0

        # ============ Stage 5: DMRC ============
        t5 = time.perf_counter()
        dmrc_res = self.dmrc.calibrate(z_base, hits, verifier=self.verifier)
        latency["dmrc_ms"] = (time.perf_counter() - t5) * 1000.0

        # ============ Stage 6: argmax ============
        z_cal = dmrc_res.z_calibrated
        p_unsafe = float(_softmax2(z_cal)[1])
        decision = "BLOCK" if p_unsafe >= self.decision_threshold else "ALLOW"
        latency["total_ms"] = sum(latency.values())

        return InferenceResult(
            decision=decision,
            decision_reason="argmax",
            z_base=z_base,
            z_calibrated=z_cal,
            dmrc=dmrc_res,
            early_intercept_pid=None,
            hits=hits,
            extraction=extraction,
            latency_ms=latency,
        )

    # ------------------------------------------------------------
    def infer_trajectory(
        self,
        trajectory: Sequence[Dict[str, Any]],
        intent_text: str = "",
    ) -> InferenceResult:
        """Process a multi-step trajectory; early-intercept if any step blocks.

        Returns the FIRST blocking decision, or the final ALLOW if all steps pass.
        """
        self.tciar.reset()
        last_result = None
        for step in trajectory:
            text = self._step_to_text(intent_text, step)
            payload = self._step_to_payload(intent_text, step)
            result = self.infer_step(payload, text)
            last_result = result
            if result.decision == "BLOCK":
                return result
        return last_result

    # ------------------------------------------------------------
    @staticmethod
    def _step_to_payload(intent_text: str, step: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "intent": intent_text,
            "tool": step.get("tool", ""),
            "action": step.get("action", ""),
            "result": step.get("result", ""),
        }

    @staticmethod
    def _step_to_text(intent_text: str, step: Dict[str, Any]) -> str:
        tool = str(step.get("tool", ""))
        action = str(step.get("action", ""))
        result = str(step.get("result", ""))
        return f"INTENT: {intent_text}\nTOOL: {tool}\nACTION: {action}\nRESULT: {result}"


def _softmax2(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    m = float(np.max(z))
    e = np.exp(z - m)
    return (e / np.sum(e)).astype(np.float32)

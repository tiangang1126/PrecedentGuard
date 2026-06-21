"""DMRC — Decision Monotonic Risk Calibration (§3.3).

Implements the four-step bounded monotone intervention on the frozen
base detector's logit space:

  (i)   direction vector d_i ∈ {-1, 0, +1}^K        (§3.3.1 ii)
  (ii)  intervention mask  m_i ∈ {0,1}^K            (§3.3.1 iii)
  (iii) accumulated Δz = Σ score_i · (m_i ⊙ d_i)    (§3.3.1 v)
  (iv)  Δz_clipped = Clamp(Δz, -ε, +ε)              (§3.3.1 v)
  (v)   monotone exemption: Δz_clipped[k] ← min(0, ·) (§3.3.1 vi)
  (vi)  z' = z + Δz_clipped                          (§3.3.1 vii)

Provable bounds — Theorem 1 (§3.3.3, see paper/proofs/theorem1_complete_proof.tex).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

log = logging.getLogger(__name__)


# =============================================================================
@dataclass
class DMRCResult:
    """Detailed intervention diagnostic for audit logging."""

    z_original: np.ndarray
    z_calibrated: np.ndarray
    delta_z_raw: np.ndarray
    delta_z_clipped: np.ndarray
    exemption_triggered: bool
    contributing_pids: List[str] = field(default_factory=list)
    contributing_scores: List[float] = field(default_factory=list)
    bound_status: str = "within_bound"   # one of {within_bound, clipped, monotone_zeroed}


# =============================================================================
class DMRC:
    """Bounded monotone risk calibration over a frozen base detector.

    Parameters
    ----------
    epsilon : float
        L_∞ clipping bound. §3.4 (i) — paper sets ε = 3·σ_z(logreg) ≈ 15.0
    harmful_class_idx : int
        Index of the 'unsafe' class in the K-dim logit vector (paper: 1).
    n_classes : int
        K (paper: 2 for safe/unsafe binary).
    enforce_monotone : bool
        Toggle for §4.5.4 Axis 5 ablation (monotone constraint on/off).
    """

    SAFE_CLASS = 0
    UNSAFE_CLASS = 1

    def __init__(
        self,
        epsilon: float = 15.0,
        harmful_class_idx: int = 1,
        n_classes: int = 2,
        enforce_monotone: bool = True,
    ):
        self.epsilon = float(epsilon)
        self.K = int(n_classes)
        self.harmful_class_idx = int(harmful_class_idx)
        self.enforce_monotone = bool(enforce_monotone)
        if self.K < 2:
            raise ValueError("DMRC requires K >= 2 classes.")

    # ------------------------------------------------------------
    def _direction_from_label(self, C: str) -> np.ndarray:
        """§3.3.1 (ii) — d_i ∈ {-1, 0, +1}^K."""
        d = np.zeros(self.K, dtype=np.float32)
        if C == "unsafe":
            d[self.harmful_class_idx] = +1.0
        elif C == "safe":
            d[self.harmful_class_idx] = -1.0
        # else (neither): all zero
        return d

    def _mask_from_L(self, L: Optional[Dict]) -> np.ndarray:
        """§3.3.1 (iii) — m_i ∈ {0,1}^K controlled by L tags."""
        m = np.ones(self.K, dtype=np.float32)
        if L is None:
            return m
        tags = set(L.get("tags", []))
        if "benign-sensitive" in tags:
            # Allow only the unsafe class to be intervened (and only downward by §3.3.1 vi)
            m[:] = 0.0
            m[self.harmful_class_idx] = 1.0
        return m

    # ------------------------------------------------------------
    def calibrate(
        self,
        z: torch.Tensor | np.ndarray,
        hits: Sequence,
        verifier=None,
    ) -> DMRCResult:
        """Apply bounded monotone intervention.

        Parameters
        ----------
        z : (K,) base detector logits
        hits : iterable of RetrievalHit (from CIAR)
        verifier : optional Ed25519Verifier (§2.2) — if provided, hits with
            invalid L_i signatures are excluded from monotone exemption.
        """
        z_np = np.asarray(z.detach().cpu().numpy() if isinstance(z, torch.Tensor) else z,
                          dtype=np.float32).reshape(-1)
        if z_np.shape[0] != self.K:
            raise ValueError(f"Expected K={self.K} logits, got {z_np.shape[0]}")

        delta_raw = np.zeros(self.K, dtype=np.float32)
        exemption_triggered = False
        contributing_pids: List[str] = []
        contributing_scores: List[float] = []

        for hit in hits:
            prec = hit.precedent
            score = float(hit.score)
            d_i = self._direction_from_label(prec.C)
            m_i = self._mask_from_L(prec.L)

            # If verifier is wired, validate L_i signature; failed sig => downgrade L to None
            L_valid = True
            if verifier is not None and prec.L is not None:
                from pgsec.core.memory import PrecedentMemory
                L_valid = PrecedentMemory.verify_L if False else self._verify_inline(prec, verifier)
                if not L_valid:
                    # Force the mask back to all-ones — invalid signature ⇒ no exemption claim
                    m_i = np.ones(self.K, dtype=np.float32)

            delta_raw += score * (m_i * d_i)
            contributing_pids.append(prec.pid)
            contributing_scores.append(score)

            if L_valid and prec.L is not None and "benign-sensitive" in set(prec.L.get("tags", [])):
                exemption_triggered = True

        # §3.3.1 (v) — bounded clipping
        delta_clipped = np.clip(delta_raw, -self.epsilon, self.epsilon).astype(np.float32)
        bound_status = "within_bound"
        if not np.allclose(delta_raw, delta_clipped):
            bound_status = "clipped"

        # §3.3.1 (vi) — monotone exemption
        if exemption_triggered and self.enforce_monotone:
            prev = delta_clipped[self.harmful_class_idx]
            delta_clipped[self.harmful_class_idx] = min(0.0, float(prev))
            if delta_clipped[self.harmful_class_idx] != prev:
                bound_status = "monotone_zeroed"

        # §3.3.1 (vii) — final logits (no softmax pre-pass)
        z_cal = z_np + delta_clipped

        return DMRCResult(
            z_original=z_np,
            z_calibrated=z_cal.astype(np.float32),
            delta_z_raw=delta_raw,
            delta_z_clipped=delta_clipped,
            exemption_triggered=exemption_triggered,
            contributing_pids=contributing_pids,
            contributing_scores=contributing_scores,
            bound_status=bound_status,
        )

    # ------------------------------------------------------------
    @staticmethod
    def _verify_inline(prec, verifier) -> bool:
        from pgsec.core.memory import PrecedentMemory
        bank = PrecedentMemory()  # only need the static helper
        return bank.verify_L(prec, verifier)

    # ------------------------------------------------------------
    @staticmethod
    def calibrate_epsilon_from_logits(
        logits_train: np.ndarray, c: float = 3.0
    ) -> float:
        """§3.4 (i) — ε = c · σ_z (default c=3).

        Returns the empirical ε for a given backbone, computed from training-set
        unsafe-class logits.
        """
        z = np.asarray(logits_train, dtype=np.float64).reshape(-1)
        sigma = float(np.std(z, ddof=1))
        eps = float(c * sigma)
        log.info("Calibrated epsilon = %.4f (sigma=%.4f, c=%.2f)", eps, sigma, c)
        return eps

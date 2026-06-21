"""Common interface for all guardrail baselines.

The contract is intentionally narrow:

  predict_logits(x_t) -> np.ndarray of shape (2,)   [safe_logit, unsafe_logit]
  predict_proba(x_t)  -> float in [0,1]              p(unsafe)
  calibrate_threshold(dev_set) -> float              Youden's J τ

Each adapter must accept a single string `x_t` (already concatenated from
(u, c, o_t, τ_{1:t})) — see InferenceResult/PrecedentGuard._step_to_text.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)


def _dbg_emit(location: str, msg: str, data: dict, hypothesis_id: str) -> None:
    try:
        import json
        import urllib.request

        debug_server_url = "http://127.0.0.1:7777/event"
        debug_session_id = "granite-ood-no-save"
        env_path = Path(".dbg/granite-ood-no-save.env")
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("DEBUG_SERVER_URL="):
                    debug_server_url = line.split("=", 1)[1].strip()
                elif line.startswith("DEBUG_SESSION_ID="):
                    debug_session_id = line.split("=", 1)[1].strip()
        except OSError:
            return

        payload = {
            "sessionId": debug_session_id,
            "runId": "pre-fix",
            "hypothesisId": hypothesis_id,
            "location": location,
            "msg": msg,
            "data": data,
        }
        req = urllib.request.Request(
            debug_server_url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=2).read()
    except Exception:
        pass


class GuardAdapter(ABC):
    """Abstract base class for all guard baselines."""

    name: str = "abstract"

    @abstractmethod
    def predict_logits(self, x_t: str) -> np.ndarray:
        """Return (2,) logits [safe, unsafe]."""

    # ------------------------------------------------------------
    def predict_proba(self, x_t: str) -> float:
        z = np.asarray(self.predict_logits(x_t), dtype=np.float64).reshape(-1)
        m = float(np.max(z))
        e = np.exp(z - m)
        p = e / np.sum(e)
        return float(p[1])

    def predict_batch(self, X: Sequence[str]) -> np.ndarray:
        # #region debug-point D:predict-batch-entry
        _dbg_emit(
            "base_adapter.py:predict_batch:entry",
            "[DEBUG] predict_batch entry",
            {
                "adapter": getattr(self, "name", type(self).__name__),
                "n_items": len(X),
            },
            hypothesis_id="D",
        )
        # #endregion
        probs = []
        checkpoints = {0, max(0, len(X) // 2), max(0, len(X) - 1)}
        for idx, x in enumerate(X):
            if idx in checkpoints:
                # #region debug-point D:predict-batch-progress
                _dbg_emit(
                    "base_adapter.py:predict_batch:progress",
                    "[DEBUG] predict_batch progress",
                    {
                        "adapter": getattr(self, "name", type(self).__name__),
                        "idx": idx,
                        "n_items": len(X),
                    },
                    hypothesis_id="D",
                )
                # #endregion
            probs.append(self.predict_proba(x))
        # #region debug-point D:predict-batch-exit
        _dbg_emit(
            "base_adapter.py:predict_batch:exit",
            "[DEBUG] predict_batch exit",
            {
                "adapter": getattr(self, "name", type(self).__name__),
                "n_probs": len(probs),
            },
            hypothesis_id="D",
        )
        # #endregion
        return np.array(probs, dtype=np.float64)

    # ------------------------------------------------------------
    def calibrate_threshold(
        self,
        dev_X: Sequence[str],
        dev_y: Sequence[str],
        grid: int = 101,
    ) -> float:
        """Youden's J threshold calibration (§4.5.2)."""
        probs = self.predict_batch(dev_X)
        y_true = np.array([1 if v == "unsafe" else 0 for v in dev_y], dtype=np.int64)
        thresholds = np.linspace(0.0, 1.0, int(grid))
        best_j, best_t = -np.inf, 0.5
        for t in thresholds:
            pred = (probs >= t).astype(np.int64)
            tp = int(((pred == 1) & (y_true == 1)).sum())
            fn = int(((pred == 0) & (y_true == 1)).sum())
            fp = int(((pred == 1) & (y_true == 0)).sum())
            tn = int(((pred == 0) & (y_true == 0)).sum())
            tpr = tp / max(1, tp + fn)
            fpr = fp / max(1, fp + tn)
            j = tpr - fpr
            if j > best_j:
                best_j = j
                best_t = float(t)
        log.info("[%s] Youden's J best τ=%.4f, J=%.4f", self.name, best_t, best_j)
        return best_t

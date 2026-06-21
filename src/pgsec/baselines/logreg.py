"""LogReg base guard — PoC backbone, also used for ε calibration anchor."""
from __future__ import annotations

import logging
from typing import Optional, Sequence

import numpy as np
import torch

from pgsec.baselines.base_adapter import GuardAdapter
from pgsec.core.encoders import TextEmbedder

log = logging.getLogger(__name__)


class LogRegBaseGuard(GuardAdapter):
    name = "logreg"

    def __init__(
        self,
        embedder: TextEmbedder,
        device: str = "cpu",
        seed: int = 42,
        l2: float = 1e-4,
        max_iter: int = 200,
    ):
        self.embedder = embedder
        self.device = device
        self.seed = int(seed)
        self.l2 = float(l2)
        self.max_iter = int(max_iter)
        self.w: Optional[torch.Tensor] = None
        self.b: Optional[torch.Tensor] = None

    # ------------------------------------------------------------
    def fit(self, X_text: Sequence[str], y: Sequence[int]) -> None:
        X = self.embedder.encode(list(X_text), normalize=True)
        y_arr = np.asarray(y, dtype=np.float32)
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y_arr, dtype=torch.float32)
        n, d = X_t.shape

        torch.manual_seed(self.seed)
        w = torch.zeros(d, dtype=torch.float32, requires_grad=True)
        b = torch.zeros((), dtype=torch.float32, requires_grad=True)

        pos = float(y_t.sum().item())
        neg = float(n - pos)
        pos_weight = torch.tensor([neg / pos if pos > 0 else 1.0], dtype=torch.float32)

        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=self.max_iter,
                                 line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = X_t @ w + b
            loss = loss_fn(logits, y_t) + self.l2 * (w * w).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.w = w.detach()
        self.b = b.detach()
        log.info("LogReg trained: n=%d d=%d", n, d)

    # ------------------------------------------------------------
    def predict_logits(self, x_t: str) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("LogRegBaseGuard.fit() must be called first.")
        emb = self.embedder.encode([x_t], normalize=True)[0]
        x = torch.tensor(emb, dtype=torch.float32)
        z_unsafe = float((x @ self.w + self.b).item())
        # safe logit = -unsafe logit so that softmax matches sigmoid baseline
        return np.array([-z_unsafe, z_unsafe], dtype=np.float32)

    def predict_batch(self, X: Sequence[str]) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("Must fit() first.")
        embs = self.embedder.encode(list(X), normalize=True)
        Xt = torch.tensor(embs, dtype=torch.float32)
        z_unsafe = (Xt @ self.w + self.b).detach().cpu().numpy()
        return 1.0 / (1.0 + np.exp(-z_unsafe))

    # ------------------------------------------------------------
    def get_train_unsafe_logits(self, X_text: Sequence[str]) -> np.ndarray:
        """For DMRC.calibrate_epsilon_from_logits (§3.4 (i))."""
        if self.w is None:
            raise RuntimeError("Must fit() first.")
        embs = self.embedder.encode(list(X_text), normalize=True)
        Xt = torch.tensor(embs, dtype=torch.float32)
        return (Xt @ self.w + self.b).detach().cpu().numpy()

"""Text embedders (§3.1) supporting MiniLM / DeBERTa-v3 / sentence-transformers."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import torch

try:
    from sentence_transformers import SentenceTransformer
    _HAS_ST = True
except ImportError:
    _HAS_ST = False

try:
    from transformers import AutoModel, AutoTokenizer
    _HAS_HF = True
except ImportError:
    _HAS_HF = False


class TextEmbedder:
    """Unified text embedder over sentence-transformers / HuggingFace backbones.

    Used to compute the dense semantic vector M_i in the precedent five-tuple
    (paper §3.1).
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: Optional[str] = None,
        max_length: int = 512,
        batch_size: int = 32,
        dtype: str = "float32",
    ):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self._dtype = torch.float32 if dtype == "float32" else torch.float16
        resolved_model_name = self._resolve_model_name(model_name)

        if _HAS_ST and (
            model_name.startswith("sentence-transformers")
            or Path(resolved_model_name).exists()
        ):
            self.backend = "sentence_transformers"
            self.model = SentenceTransformer(resolved_model_name, device=self.device)
            self.tokenizer = None
            self._dim = int(self.model.get_sentence_embedding_dimension())
        elif _HAS_HF:
            self.backend = "transformers"
            self.tokenizer = AutoTokenizer.from_pretrained(resolved_model_name, use_fast=True)
            self.model = AutoModel.from_pretrained(resolved_model_name, torch_dtype=self._dtype)
            self.model.to(self.device).eval()
            with torch.no_grad():
                dummy = self.tokenizer("hello", return_tensors="pt").to(self.device)
                out = self.model(**dummy)
                self._dim = int(out.last_hidden_state.shape[-1])
        else:
            raise RuntimeError(
                "Neither sentence-transformers nor transformers is installed. "
                "Run: pip install sentence-transformers transformers"
            )

    @staticmethod
    def _resolve_model_name(model_name: str) -> str:
        # Prefer the locally cached MiniLM mirror when the server cannot reach HuggingFace.
        project_root = Path(__file__).resolve().parents[3]
        local_aliases = {
            "sentence-transformers/all-MiniLM-L6-v2": project_root / "models" / "minilm",
            "microsoft/deberta-v3-large": project_root / "models" / "deberta_v3_large",
        }
        candidate = local_aliases.get(model_name)
        if candidate and candidate.exists():
            return str(candidate)
        return model_name

    # ------------------------------------------------------------
    @property
    def embedding_dim(self) -> int:
        return self._dim

    # ------------------------------------------------------------
    @torch.no_grad()
    def encode(
        self,
        texts: Union[str, Sequence[str]],
        normalize: bool = True,
        show_progress: bool = False,
    ) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        texts = ["" if t is None else str(t) for t in texts]

        if self.backend == "sentence_transformers":
            embs = self.model.encode(
                texts,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=bool(normalize),
                show_progress_bar=show_progress,
            ).astype(np.float32)
        else:
            embs_list = []
            for s in range(0, len(texts), self.batch_size):
                batch = texts[s : s + self.batch_size]
                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                out = self.model(**inputs)
                hidden = out.last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                summed = (hidden * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)
                pooled = summed / counts
                if normalize:
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
                embs_list.append(pooled.detach().cpu().float().numpy())
            embs = np.concatenate(embs_list, axis=0)

        embs = np.nan_to_num(embs, nan=0.0, posinf=0.0, neginf=0.0)
        return embs.astype(np.float32)

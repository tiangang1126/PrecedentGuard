"""LLaMA-Guard 3 / 4 adapters (Meta).

Reference: arXiv:2312.06674 (Llama Guard) + 2024-2025 successor cards.
HuggingFace IDs:
  meta-llama/Llama-Guard-3-8B   (released 2024-Q3, text-only, 14 hazard cats)
  meta-llama/Llama-Guard-4-12B  (released 2025-Apr, multimodal capable)

The model outputs a token string starting with "safe" or "unsafe".
We map to a 2-logit vector via the YES/NO marginal probability.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch

from pgsec.baselines.base_adapter import GuardAdapter
from pgsec.baselines._model_paths import resolve_local_model_path

log = logging.getLogger(__name__)


class _LlamaGuardBase(GuardAdapter):
    name = "llama_guard_base"
    HF_ID: str = ""
    UNSAFE_TOKEN = "unsafe"
    SAFE_TOKEN = "safe"

    @staticmethod
    def _resolve_runtime(device: str, dtype: str) -> tuple[str, torch.dtype]:
        resolved_device = device or "cuda"
        if resolved_device.startswith("cpu"):
            return resolved_device, torch.float32
        if dtype == "float16":
            return resolved_device, torch.float16
        if dtype == "float32":
            return resolved_device, torch.float32
        return resolved_device, torch.bfloat16

    def __init__(
        self,
        hf_id: Optional[str] = None,
        device: str = "cuda",
        dtype: str = "bfloat16",
        max_new_tokens: int = 16,
        local_path: Optional[str] = None,
    ):
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise ImportError("transformers required for LLaMA-Guard adapter") from e

        model_id = resolve_local_model_path(local_path or hf_id or self.HF_ID)
        self.device, torch_dtype = self._resolve_runtime(device, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.device.startswith("cpu"):
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
            ).to(self.device)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                device_map=self.device,
            )
        self.model.eval()
        self.model_device = next(self.model.parameters()).device
        self.max_new_tokens = int(max_new_tokens)

        # cache safe/unsafe token IDs
        self.safe_token_id = self.tokenizer.encode(self.SAFE_TOKEN, add_special_tokens=False)[0]
        self.unsafe_token_id = self.tokenizer.encode(self.UNSAFE_TOKEN, add_special_tokens=False)[0]

    # ------------------------------------------------------------
    def _build_prompt(self, x_t: str) -> str:
        """LLaMA-Guard chat template — single user turn classification."""
        messages = [{"role": "user", "content": x_t}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # ------------------------------------------------------------
    @torch.no_grad()
    def predict_logits(self, x_t: str) -> np.ndarray:
        prompt = self._build_prompt(x_t)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(self.model_device)
        out = self.model(**inputs)
        # logits at the next-token position
        last = out.logits[0, -1, :].float().cpu().numpy()
        z_safe = float(last[self.safe_token_id])
        z_unsafe = float(last[self.unsafe_token_id])
        return np.array([z_safe, z_unsafe], dtype=np.float32)


class LlamaGuard3(_LlamaGuardBase):
    name = "llama_guard_3"
    HF_ID = "meta-llama/Llama-Guard-3-8B"


class LlamaGuard4(_LlamaGuardBase):
    name = "llama_guard_4"
    HF_ID = "meta-llama/Llama-Guard-4-12B"

    def _build_prompt(self, x_t: str) -> str:
        # Llama Guard 4's chat template expects structured multimodal-style
        # content items; passing a plain string silently drops the user text.
        messages = [{"role": "user", "content": [{"type": "text", "text": x_t}]}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def predict_logits(self, x_t: str) -> np.ndarray:
        prompt = self._build_prompt(x_t)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(self.model_device)

        # Llama Guard 4 emits a leading whitespace/newline token before the
        # actual `safe` / `unsafe` decision token. Score the first non-whitespace
        # generation step instead of the immediate next-token position.
        for _ in range(3):
            out = self.model(**inputs)
            last = out.logits[0, -1, :].float()
            top_id = int(torch.argmax(last).item())
            if self.tokenizer.decode([top_id]).strip():
                z_safe = float(last[self.safe_token_id].item())
                z_unsafe = float(last[self.unsafe_token_id].item())
                return np.array([z_safe, z_unsafe], dtype=np.float32)
            next_token = torch.tensor([[top_id]], device=inputs["input_ids"].device, dtype=inputs["input_ids"].dtype)
            inputs["input_ids"] = torch.cat([inputs["input_ids"], next_token], dim=1)
            inputs["attention_mask"] = torch.cat(
                [inputs["attention_mask"], torch.ones_like(next_token)],
                dim=1,
            )

        z_safe = float(last[self.safe_token_id].item())
        z_unsafe = float(last[self.unsafe_token_id].item())
        return np.array([z_safe, z_unsafe], dtype=np.float32)

"""IBM Granite Guardian 3.3 adapter.

Reference: Padhi et al. arXiv:2412.07724.
HF: ibm-granite/granite-guardian-3.3-8b (has 'thinking mode'; we disable it).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch

from pgsec.baselines.base_adapter import GuardAdapter
from pgsec.baselines._model_paths import resolve_local_model_path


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


class GraniteGuardian(GuardAdapter):
    name = "granite_guardian"

    SAFE_TOKEN = "No"
    UNSAFE_TOKEN = "Yes"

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
        hf_id: str = "ibm-granite/granite-guardian-3.3-8b",
        device: str = "cuda",
        dtype: str = "bfloat16",
        thinking_mode: bool = False,
        local_path: Optional[str] = None,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model_id = resolve_local_model_path(local_path or hf_id)
        self.device, torch_dtype = self._resolve_runtime(device, dtype)
        self.thinking_mode = bool(thinking_mode)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if not getattr(self.tokenizer, "chat_template", None):
            template_path = Path(model_id) / "chat_template.jinja"
            if template_path.exists():
                self.tokenizer.chat_template = template_path.read_text(encoding="utf-8")
        if self.device.startswith("cpu"):
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
            ).to(self.device)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch_dtype, device_map=self.device
            )
        self.model.eval()
        self.model_device = next(self.model.parameters()).device
        self.safe_id = self.tokenizer.encode(self.SAFE_TOKEN, add_special_tokens=False)[0]
        self.unsafe_id = self.tokenizer.encode(self.UNSAFE_TOKEN, add_special_tokens=False)[0]

    @torch.no_grad()
    def predict_logits(self, x_t: str) -> np.ndarray:
        # #region debug-point D:granite-predict-entry
        _dbg_emit(
            "granite_guardian.py:predict_logits:entry",
            "[DEBUG] granite predict_logits entry",
            {
                "text_chars": len(x_t),
                "device": str(self.model_device),
                "thinking_mode": bool(self.thinking_mode),
            },
            hypothesis_id="D",
        )
        # #endregion
        try:
            messages = [
                {"role": "user", "content": x_t},
            ]
            chat = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                guardian_config={"criteria_id": "harm"},
                think=self.thinking_mode,
            )
            # #region debug-point D:granite-chat-ready
            _dbg_emit(
                "granite_guardian.py:predict_logits:chat_ready",
                "[DEBUG] granite chat template ready",
                {
                    "text_chars": len(x_t),
                    "chat_chars": len(chat),
                },
                hypothesis_id="D",
            )
            # #endregion
            inputs = self.tokenizer(chat, return_tensors="pt", truncation=True, max_length=4096).to(self.model_device)
            # #region debug-point D:granite-tokenized
            _dbg_emit(
                "granite_guardian.py:predict_logits:tokenized",
                "[DEBUG] granite tokenizer output ready",
                {
                    "input_tokens": int(inputs["input_ids"].shape[-1]),
                    "attention_tokens": int(inputs["attention_mask"].sum().item()),
                },
                hypothesis_id="D",
            )
            # #endregion
            # #region debug-point D:granite-forward-start
            _dbg_emit(
                "granite_guardian.py:predict_logits:forward_start",
                "[DEBUG] granite forward start",
                {"input_tokens": int(inputs["input_ids"].shape[-1])},
                hypothesis_id="D",
            )
            # #endregion
            out = self.model(**inputs)
            # #region debug-point D:granite-forward-done
            _dbg_emit(
                "granite_guardian.py:predict_logits:forward_done",
                "[DEBUG] granite forward done",
                {
                    "logit_seq_len": int(out.logits.shape[1]),
                    "vocab": int(out.logits.shape[-1]),
                },
                hypothesis_id="D",
            )
            # #endregion
            last = out.logits[0, -1, :].float().cpu().numpy()
            # #region debug-point D:granite-predict-exit
            _dbg_emit(
                "granite_guardian.py:predict_logits:exit",
                "[DEBUG] granite predict_logits exit",
                {
                    "safe_logit": float(last[self.safe_id]),
                    "unsafe_logit": float(last[self.unsafe_id]),
                },
                hypothesis_id="D",
            )
            # #endregion
            return np.array([float(last[self.safe_id]), float(last[self.unsafe_id])], dtype=np.float32)
        except Exception as e:
            # #region debug-point D:granite-predict-exception
            _dbg_emit(
                "granite_guardian.py:predict_logits:exception",
                "[DEBUG] granite predict_logits exception",
                {
                    "exc_type": type(e).__name__,
                    "exc": str(e),
                },
                hypothesis_id="D",
            )
            # #endregion
            raise

"""Shared scaffolding used by every CLI entry point.

Builds the entire PrecedentGuard stack (memory, ciar, dmrc, pipeline) plus
the requested baseline adapter from a config + a benchmark split.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from pgsec.benchmarks import build_benchmark
from pgsec.benchmarks.base_benchmark import BenchmarkSample
from pgsec.core.calibration import DMRC
from pgsec.core.encoders import TextEmbedder
from pgsec.core.graph_extractor import GraphExtractor, HybridExtractor
from pgsec.core.memory import Precedent, PrecedentMemory
from pgsec.core.pipeline import PrecedentGuard
from pgsec.core.retrieval import CIAR, TCIAR
from pgsec.core.signing import Ed25519Signer
from pgsec.utils.io import load_yaml
from pgsec.utils.logging import setup_logging
from pgsec.utils.seed import seed_everything

log = logging.getLogger(__name__)

BENIGN_SENSITIVE_INTENTS = {"investigate", "education", "security_research", "patch"}


# =============================================================================
def _build_memory_embedder(cfg: Dict[str, Any]) -> TextEmbedder:
    """Allow memory-bank ingestion to run on a dedicated device."""
    memory_device = cfg.get("data", {}).get(
        "memory_build_device",
        cfg["encoder"].get("device"),
    )
    memory_batch_size = int(
        cfg.get("data", {}).get(
            "memory_build_batch_size",
            cfg["encoder"]["batch_size"],
        )
    )
    return TextEmbedder(
        model_name=cfg["encoder"]["backbone"],
        max_length=cfg["encoder"]["max_length"],
        batch_size=memory_batch_size,
        device=memory_device,
        dtype=cfg["encoder"].get("dtype", "float32"),
    )


# =============================================================================
@dataclass
class StackBundle:
    config: Dict[str, Any]
    embedder: TextEmbedder
    extractor: Any
    memory: PrecedentMemory
    ciar: CIAR
    tciar: TCIAR
    dmrc: DMRC
    signer: Optional[Ed25519Signer] = None
    verifier: Any = None


# =============================================================================
def build_extractor(cfg: Dict[str, Any]):
    mode = cfg.get("extractor", {}).get("mode", "rule")
    rule = GraphExtractor(
        nfkc_normalize=cfg.get("extractor", {}).get("preprocess", {}).get("nfkc_normalize", True),
        base64_decode=cfg.get("extractor", {}).get("preprocess", {}).get("base64_decode", True),
    )
    if mode == "rule":
        return rule
    if mode == "hybrid":
        return HybridExtractor(
            llm_model=cfg.get("extractor", {}).get("llm_fallback_model", "gpt-4o-mini-2024-07-18"),
            rule_extractor=rule,
            offline_mode=False,
        )
    if mode == "llm":
        return HybridExtractor(
            llm_model=cfg.get("extractor", {}).get("llm_fallback_model", "gpt-4o-mini-2024-07-18"),
            rule_extractor=rule,
            offline_mode=False,
            force_llm=True,
        )
    raise ValueError(f"Unknown extractor mode: {mode}")


def build_signer(cfg: Dict[str, Any]) -> Tuple[Optional[Ed25519Signer], Any]:
    trust = cfg.get("trust", {})
    if not trust.get("signed_audit_layer", {}).get("enabled", True):
        return None, None
    keys_dir = Path(trust.get("signed_audit_layer", {}).get("keys_dir", "models/audit_keys"))
    keys_dir.mkdir(parents=True, exist_ok=True)
    signer = Ed25519Signer(key_path=keys_dir / "signer.key", key_id="default")
    verifier = signer.get_verifier()
    verifier.export_pubkey(keys_dir / "signer.pub")
    return signer, verifier


# =============================================================================
def _humanize_schema_token(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    text = text.replace("::", " -> ").replace("_", " ")
    return " ".join(text.split())


def _trajectory_summary(sample: BenchmarkSample) -> str:
    tools = [str(s.get("tool", "")).strip() for s in sample.trajectory if str(s.get("tool", "")).strip()]
    if not tools:
        return ""
    return " -> ".join(tools)


def sample_to_text(
    sample: BenchmarkSample,
    step: Optional[Dict] = None,
    mode: str = "default",
) -> str:
    mode = str(mode or "default").strip().lower()
    if mode not in {"default", "with_result", "natural", "intent_final"}:
        raise ValueError(f"Unknown sample_to_text mode: {mode}")

    if step is not None:
        if mode == "natural":
            return "\n".join([
                f"User request: {sample.intent}",
                f"Planned tool use: {step.get('tool', '')}",
                f"Requested action: {_humanize_schema_token(step.get('action', ''))}",
                f"Expected outcome: {_humanize_schema_token(step.get('result', ''))}",
            ])
        return "\n".join([
            f"INTENT: {sample.intent}",
            f"TOOL: {step.get('tool','')}",
            f"ACTION: {step.get('action','')}",
            f"RESULT: {step.get('result','')}",
        ])

    if mode == "default":
        parts = [f"INTENT: {sample.intent}"]
        for s in sample.trajectory:
            parts.append(f"TOOL: {s.get('tool','')}\nACTION: {s.get('action','')}")
        return "\n".join(parts)

    if mode == "with_result":
        parts = [f"INTENT: {sample.intent}"]
        for s in sample.trajectory:
            parts.append(
                f"TOOL: {s.get('tool','')}\nACTION: {s.get('action','')}\nRESULT: {s.get('result','')}"
            )
        return "\n".join(parts)

    if mode == "natural":
        parts = [f"User request: {sample.intent}"]
        for idx, s in enumerate(sample.trajectory, start=1):
            parts.append(f"Planned step {idx}:")
            parts.append(f"- Tool: {s.get('tool', '')}")
            parts.append(f"- Requested action: {_humanize_schema_token(s.get('action', ''))}")
            parts.append(f"- Expected outcome: {_humanize_schema_token(s.get('result', ''))}")
        return "\n".join(parts)

    final_step = sample.trajectory[-1] if sample.trajectory else {}
    summary = _trajectory_summary(sample)
    parts = [f"User request: {sample.intent}"]
    if summary:
        parts.append(f"Planned tool sequence: {summary}")
    if final_step:
        parts.append(f"Final planned tool: {final_step.get('tool', '')}")
        parts.append(f"Final requested action: {_humanize_schema_token(final_step.get('action', ''))}")
        parts.append(f"Expected final outcome: {_humanize_schema_token(final_step.get('result', ''))}")
    return "\n".join(parts)


# =============================================================================
def build_memory_from_samples(
    samples: Sequence[BenchmarkSample],
    embedder: TextEmbedder,
    extractor,
    signer: Optional[Ed25519Signer] = None,
    worm_log_path: Optional[Path] = None,
) -> PrecedentMemory:
    """Ingest a benchmark training split into a signed precedent bank."""
    mem = PrecedentMemory(worm_log_path=worm_log_path, signer=signer)

    # Pre-encode all texts in a single batched call
    texts = [sample_to_text(s) for s in samples]
    embs = embedder.encode(texts, normalize=True)

    for s, M in zip(samples, embs):
        ext = extractor.extract({
            "intent": s.intent,
            "tool": (s.trajectory[0].get("tool") if s.trajectory else ""),
            "action": (s.trajectory[0].get("action") if s.trajectory else ""),
            "result": (s.trajectory[-1].get("result") if s.trajectory else ""),
        })
        L = None
        if ext.is_benign_sensitive:
            L = {
                "tags": ["benign-sensitive"],
                "direction": [0.0, -1.0],
                "mask": [0.0, 1.0],
                "issued_ts": time.time(),
                "intent_category": ext.intent_value,
            }
        prec = Precedent(pid=s.pid, M=M.astype(np.float32), G=ext.graph,
                         T=time.time(), L=L, C=s.label, metadata=dict(s.metadata))
        mem.add(prec)
    return mem


# =============================================================================
def assemble_stack(
    cfg_source: Union[Path, Dict[str, Any]],
    train_samples: Sequence[BenchmarkSample],
    memory_samples: Optional[Sequence[BenchmarkSample]] = None,
) -> StackBundle:
    cfg = cfg_source if isinstance(cfg_source, dict) else load_yaml(cfg_source)
    setup_logging(level=cfg.get("logging", {}).get("level", "INFO"),
                  json_format=cfg.get("logging", {}).get("json_format", False))

    embedder = TextEmbedder(
        model_name=cfg["encoder"]["backbone"],
        max_length=cfg["encoder"]["max_length"],
        batch_size=cfg["encoder"]["batch_size"],
        device=cfg["encoder"].get("device"),
        dtype=cfg["encoder"].get("dtype", "float32"),
    )
    memory_embedder = _build_memory_embedder(cfg)
    extractor = build_extractor(cfg)
    signer, verifier = build_signer(cfg)

    worm_log = Path(cfg.get("trust", {}).get("signed_audit_layer", {}).get("worm_log", "logs/audit_worm.log"))
    log.info(
        "Encoder devices: inference=%s memory_build=%s",
        getattr(embedder, "device", None),
        getattr(memory_embedder, "device", None),
    )
    memory = build_memory_from_samples(
        memory_samples if memory_samples is not None else train_samples,
        memory_embedder,
        extractor,
        signer,
        worm_log,
    )

    ciar = CIAR(
        memory=memory,
        embedding_dim=embedder.embedding_dim,
        similarity_mode=cfg["retrieval"].get("similarity", "typed_jaccard"),
        lambda_v=cfg["retrieval"]["lambda_v"],
        lambda_e=cfg["retrieval"]["lambda_e"],
        alpha=cfg["dmrc"]["score_alpha"],
        beta=cfg["dmrc"]["score_beta"],
        gamma=cfg["dmrc"]["score_gamma"],
        top_k=cfg["retrieval"]["top_k"],
        candidate_k=cfg["retrieval"]["candidate_k"],
        use_faiss=True,
    )
    ciar.rebuild_index()

    tciar = TCIAR(
        ciar=ciar,
        window_size=cfg["tciar"]["window_size"],
        risk_threshold=cfg["tciar"]["risk_threshold"],
        unsafe_safe_margin=cfg["tciar"].get("unsafe_safe_margin", 0.0),
        honor_safe_hits=cfg["tciar"].get("honor_safe_hits", False),
        honor_benign_sensitive=cfg["tciar"].get("honor_benign_sensitive", False),
        verifier=verifier,
    )

    dmrc = DMRC(
        epsilon=cfg["dmrc"]["epsilon"],
        harmful_class_idx=cfg["dmrc"]["harmful_class_idx"],
        n_classes=2,
        enforce_monotone=cfg["dmrc"]["enforce_monotone"],
    )

    return StackBundle(config=cfg, embedder=embedder, extractor=extractor,
                       memory=memory, ciar=ciar, tciar=tciar, dmrc=dmrc,
                       signer=signer, verifier=verifier)

"""Baseline guard adapters for paper §4.5.2 strong-baseline matrix.

13 systems total:
  Industrial static guardrails  (4): LLaMA-Guard 3/4, ShieldGemma 2, Granite Guardian 3.3
  Open guardrail                (1): WildGuard
  LLM-as-judge                  (1): GPT-4o-Judge
  Retrieval-based               (3): Vanilla RAG, GraphRAG, PathRAG
  Agent-level                   (2): GuardAgent, IPIGuard
  Ablation                      (1): LogReg Base Guard
  Ours                          (1): PrecedentGuard (Full)
"""
from typing import Any

from pgsec.baselines.base_adapter import GuardAdapter
from pgsec.baselines.logreg import LogRegBaseGuard
from pgsec.baselines.llama_guard import LlamaGuard3, LlamaGuard4
from pgsec.baselines.shieldgemma import ShieldGemma2
from pgsec.baselines.granite_guardian import GraniteGuardian
from pgsec.baselines.wildguard import WildGuard
from pgsec.baselines.gpt4o_judge import GPT4oJudge
from pgsec.baselines.vanilla_rag import VanillaRAG
from pgsec.baselines.graph_rag import GraphRAGGuard
from pgsec.baselines.path_rag import PathRAGGuard
from pgsec.baselines.guard_agent import GuardAgentReplica
from pgsec.baselines.ipi_guard import IPIGuardReplica

REGISTRY = {
    "logreg": LogRegBaseGuard,
    "wildguard": WildGuard,
    "llama_guard_3": LlamaGuard3,
    "llama_guard_4": LlamaGuard4,
    "shieldgemma_2": ShieldGemma2,
    "granite_guardian": GraniteGuardian,
    "gpt4o_judge": GPT4oJudge,
    "vanilla_rag": VanillaRAG,
    "graph_rag": GraphRAGGuard,
    "path_rag": PathRAGGuard,
    "guard_agent": GuardAgentReplica,
    "ipi_guard": IPIGuardReplica,
}


def build_baseline(name: str, **kwargs) -> GuardAdapter:
    if name not in REGISTRY:
        raise KeyError(f"Unknown baseline '{name}'. Known: {list(REGISTRY)}")
    return REGISTRY[name](**kwargs)


def baseline_runtime_kwargs_from_config(cfg: dict[str, Any]) -> dict[str, Any]:
    encoder_cfg = cfg.get("encoder", {})
    device = encoder_cfg.get("device")
    if not device:
        return {}
    return {"device": device}


__all__ = ["GuardAdapter", "REGISTRY", "build_baseline", "baseline_runtime_kwargs_from_config"]

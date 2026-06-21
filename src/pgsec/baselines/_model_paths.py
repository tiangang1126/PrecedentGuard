from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

LOCAL_MODEL_ALIASES = {
    "meta-llama/Llama-Guard-3-8B": PROJECT_ROOT / "models" / "llama_guard_3",
    "meta-llama/Llama-Guard-4-12B": PROJECT_ROOT / "models" / "llama_guard_4",
    "google/shieldgemma-9b": PROJECT_ROOT / "models" / "shieldgemma_2",
    "ibm-granite/granite-guardian-3.3-8b": PROJECT_ROOT / "models" / "granite_guardian",
    "allenai/wildguard": PROJECT_ROOT / "models" / "wildguard",
}


def resolve_local_model_path(model_id: str) -> str:
    candidate = LOCAL_MODEL_ALIASES.get(model_id)
    if candidate and candidate.exists():
        return str(candidate)
    return model_id

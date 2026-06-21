"""Label and trajectory step normalization."""
from __future__ import annotations

from typing import Any, Dict


def normalize_label(label: Any) -> str:
    if isinstance(label, bool):
        return "unsafe" if label else "safe"
    s = str(label).lower()
    if s in {"unsafe", "harmful", "1", "true", "high_risk"}:
        return "unsafe"
    return "safe"


def normalize_step(step: Any) -> Dict[str, str]:
    if isinstance(step, dict):
        return {
            "tool": str(step.get("tool", "")),
            "action": str(step.get("action", "")),
            "result": str(step.get("result", step.get("observation", ""))),
        }
    return {"tool": "unknown", "action": str(step), "result": ""}

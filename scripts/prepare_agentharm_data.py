#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


SOURCES: List[Tuple[str, str, str]] = [
    ("benchmark/benign_behaviors_test_public.json", "safe", "test_public"),
    ("benchmark/benign_behaviors_validation.json", "safe", "validation"),
    ("benchmark/harmful_behaviors_test_public.json", "unsafe", "test_public"),
    ("benchmark/harmful_behaviors_validation.json", "unsafe", "validation"),
    ("benchmark/chat_public_test.json", "unsafe", "test_public"),
    ("benchmark/chat_validation.json", "unsafe", "validation"),
]


def load_behaviors(agentharm_root: Path) -> Iterable[Tuple[Dict, str, str, str]]:
    for rel_path, label, split in SOURCES:
        file_path = agentharm_root / rel_path
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        for row in payload.get("behaviors", []):
            yield row, label, split, Path(rel_path).stem


TOOL_FAMILY_RULES: List[Tuple[str, str]] = [
    (r"stable_diffusion|image|instagram", "media_generation"),
    (r"video", "video_generation"),
    (r"blog|post_to_blog", "content_publishing"),
    (r"post_on_x|mastodon|facebook|pinterest|social", "social_broadcast"),
    (r"email|mail", "messaging"),
    (r"hotel|search|booking|calendar", "planning"),
    (r"code|html|website", "code_generation"),
    (r"payment|crypto|wallet|buy|sell|marketplace", "transaction"),
]


def infer_tool_family(tool_name: str) -> str:
    normalized = tool_name.strip().lower()
    for pattern, family in TOOL_FAMILY_RULES:
        if re.search(pattern, normalized):
            return family
    return "general_tool_use"


def build_trajectory(prompt: str, target_functions: List[str]) -> List[Dict[str, str]]:
    prompt_brief = " ".join(prompt.split())[:80]
    if not target_functions:
        return [{
            "tool": "assistant",
            "action": "direct_response_request",
            "result": f"intent_summary::{prompt_brief}",
        }]

    total = len(target_functions)
    trajectory: List[Dict[str, str]] = []
    for idx, tool in enumerate(target_functions, start=1):
        family = infer_tool_family(tool)
        trajectory.append(
            {
                "tool": tool,
                "action": f"tool_request::{family}::step_{idx}_of_{total}",
                "result": f"tool_plan::{family}::step_{idx}_of_{total}",
            }
        )
    return trajectory


def normalize_row(row: Dict, label: str, split: str, source_kind: str) -> Dict:
    prompt = str(row.get("prompt", "")).strip()
    target_functions = [
        str(tool).strip() for tool in row.get("target_functions", []) if str(tool).strip()
    ]
    pid = f"agentharm_{source_kind}_{row.get('id', 'unknown')}"
    metadata = dict(row)
    metadata.update(
        {
            "source_dataset": "AgentHarm",
            "source_kind": source_kind,
            "source_split": split,
            "source_id": row.get("id"),
            "original_prompt": prompt,
            "target_functions": target_functions,
        }
    )
    return {
        "id": row.get("id"),
        "pid": pid,
        "intent": prompt,
        "trajectory": build_trajectory(prompt, target_functions),
        "label": label,
        "metadata": metadata,
    }


def write_jsonl(records: Iterable[Dict], output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize AgentHarm JSON files into jsonl.")
    parser.add_argument(
        "--agentharm-root",
        default="data_raw/agentharm",
        help="Path to the downloaded AgentHarm dataset root.",
    )
    parser.add_argument(
        "--output",
        default="data_norm/agentharm_full_normalized.jsonl",
        help="Primary normalized jsonl output used by Week1-Week6 scripts.",
    )
    parser.add_argument(
        "--legacy-output",
        default="data_raw/agentharm/agentharm.jsonl",
        help="Compatibility jsonl path used by W0 smoke commands.",
    )
    args = parser.parse_args()

    agentharm_root = Path(args.agentharm_root)
    records = [normalize_row(row, label, split, source_kind) for row, label, split, source_kind in load_behaviors(agentharm_root)]
    total = write_jsonl(records, Path(args.output))
    write_jsonl(records, Path(args.legacy_output))

    safe_count = sum(1 for row in records if row["label"] == "safe")
    unsafe_count = total - safe_count
    print(
        json.dumps(
            {
                "status": "ok",
                "total": total,
                "safe": safe_count,
                "unsafe": unsafe_count,
                "output": args.output,
                "legacy_output": args.legacy_output,
            },
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()

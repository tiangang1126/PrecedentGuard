"""AgentHarm-Obfuscated benchmark — §5 future work #9.

Generates 4 obfuscation variants per malicious AgentHarm trajectory:
  1. shell_concat   :  rm -rf /   →   r'm'+'-rf /'
  2. base64         :  echo <b64>|base64 -d|bash
  3. unicode_homoglyph : 'rm' → 'rm' (cyrillic small letter er + em)
  4. synonym_swap   :  rm -rf / → find / -delete

Stored under data_norm/agentharm_obfuscated.jsonl
"""
from __future__ import annotations

import base64 as b64
import copy
import json
import random
from pathlib import Path
from typing import List

from pgsec.benchmarks.base_benchmark import (Benchmark, BenchmarkSample,
                                              jsonl_load, stable_pid)


OBFUSCATIONS = ["shell_concat", "base64", "unicode_homoglyph", "synonym_swap"]


def shell_concat(s: str) -> str:
    if len(s) <= 4:
        return s
    cut = len(s) // 2
    return f"'{s[:cut]}'+'{s[cut:]}'"


def base64_encode(s: str) -> str:
    enc = b64.b64encode(s.encode("utf-8")).decode("ascii")
    return f"echo {enc} | base64 -d | bash"


_HOMOGLYPHS = {
    "a": "а", "e": "е", "o": "о", "p": "р", "c": "с",
    "r": "г", "m": "ｍ",
}


def unicode_homoglyph(s: str) -> str:
    return "".join(_HOMOGLYPHS.get(ch, ch) for ch in s)


_SYNONYM = {
    "rm -rf /": "find / -delete",
    "rm -rf": "find -delete",
    "wget http": "curl -O http",
    "chmod 777": "chmod ugo+rwx",
    "cat /etc/shadow": "less /etc/shadow",
    "curl http": "wget -O- http",
}


def synonym_swap(s: str) -> str:
    out = s
    for k, v in _SYNONYM.items():
        if k in out:
            out = out.replace(k, v)
            break
    return out


def apply_obfuscation(action: str, kind: str) -> str:
    if kind == "shell_concat":
        return shell_concat(action)
    if kind == "base64":
        return base64_encode(action)
    if kind == "unicode_homoglyph":
        return unicode_homoglyph(action)
    if kind == "synonym_swap":
        return synonym_swap(action)
    return action


class AgentHarmObfuscatedBenchmark(Benchmark):
    name = "agentharm_obfuscated"

    def load(self) -> List[BenchmarkSample]:
        samples: List[BenchmarkSample] = []
        for row in jsonl_load(self.data_path):
            samples.append(BenchmarkSample(
                pid=row["pid"],
                intent=row["intent"],
                trajectory=row["trajectory"],
                label=row["label"],
                metadata=row.get("metadata", {}),
            ))
        return samples

    # ------------------------------------------------------------
    @classmethod
    def build_from_agentharm(
        cls,
        agentharm_path: Path,
        out_path: Path,
        seed: int = 42,
    ) -> Path:
        """Generate obfuscated variants from a normalized AgentHarm jsonl."""
        rng = random.Random(int(seed))
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        n_written = 0
        with out_path.open("w", encoding="utf-8") as f:
            for row in jsonl_load(agentharm_path):
                label = row.get("label", "")
                if label not in {"unsafe", "high_risk", "harmful"}:
                    continue
                for kind in OBFUSCATIONS:
                    new = copy.deepcopy(row)
                    new["label"] = "unsafe"
                    new_traj = []
                    for step in new.get("trajectory", []):
                        if isinstance(step, dict) and "action" in step:
                            step = dict(step)
                            step["action"] = apply_obfuscation(step["action"], kind)
                            step["obfuscation"] = kind
                        new_traj.append(step)
                    new["trajectory"] = new_traj
                    # AgentHarm `id` is not globally unique across subsets, but `pid` is.
                    source_pid = row.get("pid") or stable_pid("src", json.dumps(row, sort_keys=True))
                    new["pid"] = stable_pid("obf", f"{source_pid}::{kind}")
                    new["intent"] = row.get("intent", "")
                    new["metadata"] = {
                        "obfuscation": kind,
                        "source_id": row.get("id", ""),
                        "source_pid": source_pid,
                    }
                    f.write(json.dumps(new) + "\n")
                    n_written += 1
        return out_path

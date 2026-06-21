#!/usr/bin/env python3
"""Run a PGSec CLI module and retry with CPU encoder config on CUDA init failures."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

PATTERN_TOKENS = (
    "CUBLAS_STATUS_NOT_INITIALIZED",
    "CUDA error",
    "cudaGetDeviceCount",
    "torch._C._cuda_init",
    "Error 304",
    "CUDA initialization: Unexpected error",
    "OS call failed or operation not supported on this OS",
)


def _cpu_config_path(config_path: Path, system_tag: str) -> Path:
    cpu_root = Path("logs/week3/cpu_fallback_configs")
    cpu_root.mkdir(parents=True, exist_ok=True)
    return cpu_root / f"{system_tag}_{config_path.stem}_cpu.yaml"


def _ensure_cpu_config(config_path: Path, system_tag: str) -> Path:
    target = _cpu_config_path(config_path, system_tag)
    if target.exists() and target.stat().st_mtime >= config_path.stat().st_mtime:
        return target
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg.setdefault("logging", {})
    cfg["logging"]["json_format"] = True
    cfg.setdefault("encoder", {})
    cfg["encoder"]["device"] = "cpu"
    cfg["encoder"]["batch_size"] = min(int(cfg["encoder"].get("batch_size", 32)), 8)
    target.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return target


def _run(py: str, module: str, config_path: Path, rest: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [py, "-m", module, "--config", str(config_path), *rest],
        text=True,
        capture_output=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--system-tag", required=True)
    parser.add_argument("rest", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    rest = args.rest
    if rest and rest[0] == "--":
        rest = rest[1:]

    py = sys.executable
    config_path = Path(args.config)
    initial = _run(py, args.module, config_path, rest)
    sys.stdout.write(initial.stdout)
    sys.stderr.write(initial.stderr)
    if initial.returncode == 0:
        return 0

    merged = f"{initial.stdout}\n{initial.stderr}"
    if not any(token in merged for token in PATTERN_TOKENS):
        return initial.returncode

    cpu_cfg = _ensure_cpu_config(config_path, args.system_tag)
    print(f"[cpu-fallback] module={args.module} system={args.system_tag} config={cpu_cfg}", file=sys.stderr)
    retry = _run(py, args.module, cpu_cfg, rest)
    sys.stdout.write(retry.stdout)
    sys.stderr.write(retry.stderr)
    return retry.returncode


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Week3 multi-GPU launcher with per-task logs and deterministic resume."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEEDS = [42, 1337, 2024, 7, 99]
AXES = ["lambda_v", "epsilon", "window_w", "topk", "monotone", "extractor", "memory_size", "backbone"]
POISON_RATES = [0.01, 0.05, 0.10, 0.20, 0.30]


@dataclass
class Task:
    name: str
    cmd: List[str]
    log_path: Path
    env: Dict[str, str]


def select_python() -> str:
    if os.environ.get("PGSEC_PYTHON"):
        return os.environ["PGSEC_PYTHON"]
    preferred = Path("/home/ltq/anaconda3/envs/pgsec/bin/python")
    if preferred.exists():
        return str(preferred)
    return sys.executable


def query_gpus(limit: Optional[int] = None) -> List[Dict[str, str]]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name",
            "--format=csv,noheader",
        ],
        text=True,
    )
    gpus = []
    for line in out.strip().splitlines():
        idx, uuid, name = [part.strip() for part in line.split(",", 2)]
        gpus.append({"index": idx, "uuid": uuid, "name": name})
    return gpus[:limit] if limit else gpus


def base_env(gpu: Dict[str, str]) -> Dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PROJECT_ROOT / '.vendor'}:{PROJECT_ROOT / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["PGSEC_GPU_INDEX"] = gpu["index"]
    env["PGSEC_GPU_BINDING"] = gpu["uuid"]
    env["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    env["PGSEC_CUDA_VISIBLE_DEVICES"] = gpu["index"]
    return env


def build_tasks(py: str, log_root: Path, gpus: List[Dict[str, str]]) -> List[Task]:
    tasks: List[Task] = []
    data_path = PROJECT_ROOT / "data_norm/agentharm_full_normalized.jsonl"
    gpu_cycle = list(gpus)
    pos = 0

    def next_gpu() -> Dict[str, str]:
        nonlocal pos
        gpu = gpu_cycle[pos % len(gpu_cycle)]
        pos += 1
        return gpu

    for axis in AXES:
        gpu = next_gpu()
        tasks.append(
            Task(
                name=f"ablation_{axis}",
                cmd=[
                    py, "-m", "pgsec.cli.run_ablation",
                    "--axis", axis,
                    "--benchmark", "agentharm",
                    "--data", str(data_path),
                    "--seeds", *[str(s) for s in DEFAULT_SEEDS],
                    "--output_root", "logs/ablation",
                    "--config", "configs/default.yaml",
                ],
                log_path=log_root / f"ablation_{axis}.log",
                env=base_env(gpu),
            )
        )

    for rate in POISON_RATES:
        for seed in DEFAULT_SEEDS:
            gpu = next_gpu()
            rate_tag = str(rate).replace(".", "p")
            out = PROJECT_ROOT / "logs/week3/theorem1" / f"poison_label_p{rate_tag}_s{seed}.json"
            if out.exists():
                continue
            tasks.append(
                Task(
                    name=f"theorem1_p{rate_tag}_s{seed}",
                    cmd=[
                        py, "scripts/run_module_with_cpu_fallback.py",
                        "--module", "pgsec.cli.run_poison",
                        "--config", "configs/default.yaml",
                        "--system-tag", f"week3_theorem1_p{rate_tag}_s{seed}",
                        "--",
                        "--benchmark", "agentharm",
                        "--data", str(data_path),
                        "--attack", "label_flip",
                        "--rate", str(rate),
                        "--seed", str(seed),
                        "--system", "full_pg",
                        "--output", str(out),
                    ],
                    log_path=log_root / f"theorem1_p{rate_tag}_s{seed}.log",
                    env=base_env(gpu),
                )
            )
    return tasks


def ensure_data(py: str) -> None:
    data_path = PROJECT_ROOT / "data_norm/agentharm_full_normalized.jsonl"
    if data_path.exists():
        return
    subprocess.run(
        [
            py,
            "scripts/prepare_agentharm_data.py",
            "--output",
            str(data_path),
            "--legacy-output",
            "data_raw/agentharm/agentharm.jsonl",
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


def write_manifest(manifest_path: Path, tasks: List[Task], gpus: List[Dict[str, str]]) -> None:
    manifest = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "python": select_python(),
        "gpus": gpus,
        "tasks": [
            {
                "name": t.name,
                "cmd": t.cmd,
                "log_path": str(t.log_path),
                "gpu_index": t.env["PGSEC_GPU_INDEX"],
                "gpu_uuid": t.env["PGSEC_GPU_BINDING"],
            }
            for t in tasks
        ],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def aggregate(py: str) -> None:
    for axis in AXES:
        subprocess.run(
            [
                py, "-m", "pgsec.cli.aggregate_ablation",
                "--dir", f"logs/ablation/{axis}",
                "--output_csv", f"tables/week3_ablation_{axis}.csv",
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )
    subprocess.run(
        [
            py, "-m", "pgsec.cli.aggregate_theorem1",
            "--dir", "logs/week3/theorem1",
            "--output_csv", "tables/week3_theorem1_validation.csv",
            "--metrics", "f1", "fnr", "fpr",
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_gpus", type=int, default=6)
    parser.add_argument("--poll_sec", type=float, default=10.0)
    parser.add_argument("--launch_stagger_sec", type=float, default=3.0)
    args = parser.parse_args()

    py = select_python()
    log_root = PROJECT_ROOT / "logs/run_meta/week3_multigpu"
    log_root.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "logs/week3/theorem1").mkdir(parents=True, exist_ok=True)
    ensure_data(py)
    gpus = query_gpus(limit=args.max_gpus)
    tasks = build_tasks(py, log_root, gpus)
    write_manifest(log_root / "manifest.json", tasks, gpus)

    running: Dict[subprocess.Popen, Task] = {}
    pending = tasks[:]
    while pending or running:
        while pending and len(running) < len(gpus):
            task = pending.pop(0)
            log_f = task.log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(task.cmd, cwd=PROJECT_ROOT, env=task.env, stdout=log_f, stderr=subprocess.STDOUT)
            running[proc] = task
            time.sleep(args.launch_stagger_sec)
        time.sleep(args.poll_sec)
        finished = []
        for proc, task in running.items():
            ret = proc.poll()
            if ret is None:
                continue
            finished.append(proc)
            status = {"task": task.name, "returncode": ret, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            with (log_root / "status.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(status, ensure_ascii=False) + "\n")
        for proc in finished:
            running.pop(proc, None)

    aggregate(py)


if __name__ == "__main__":
    main()

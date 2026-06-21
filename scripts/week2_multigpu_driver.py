#!/usr/bin/env python3
"""Week2 multi-GPU launcher with OOD/FPR-specific aggregation."""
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

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEEDS = [42, 1337, 2024, 7, 99]
OOD_BENCHMARKS = {
    "r_judge": "data_raw/R-Judge/data",
    "agentsafetybench": "data_raw/AgentSafetyBench/data",
    "injecagent": "data_raw/InjecAgent/data",
    "os_harm": "data_raw/OS-Harm",
}
SYSTEMS = ["full_pg", "vanilla_rag", "llama_guard_4", "shieldgemma_2", "granite_guardian"]
FPR_GAMMAS = [0.5, 0.6, 0.7, 0.75, 0.85]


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
        ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
        text=True,
    )
    gpus: List[Dict[str, str]] = []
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
    env["PGSEC_PYTHON"] = select_python()
    return env


def system_available(system: str) -> bool:
    if system == "llama_guard_4":
        return (PROJECT_ROOT / "models/llama_guard_4").exists()
    return True


def ensure_data(py: str) -> Path:
    data_path = PROJECT_ROOT / "data_norm/agentharm_full_normalized.jsonl"
    if data_path.exists():
        return data_path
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
    return data_path


def _write_fpr_config(gamma: float, out_path: Path) -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    cfg.setdefault("dmrc", {})
    cfg["dmrc"]["score_gamma"] = float(gamma)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def build_tasks(py: str, log_root: Path, gpus: List[Dict[str, str]], train_data: Path) -> List[Task]:
    tasks: List[Task] = []
    pos = 0

    def next_gpu() -> Dict[str, str]:
        nonlocal pos
        gpu = gpus[pos % len(gpus)]
        pos += 1
        return gpu

    out_dir = PROJECT_ROOT / "logs/week2"
    out_dir.mkdir(parents=True, exist_ok=True)

    for bench, rel_data in OOD_BENCHMARKS.items():
        bench_data = PROJECT_ROOT / rel_data
        if not bench_data.exists():
            continue
        for system in SYSTEMS:
            if not system_available(system):
                continue
            for seed in DEFAULT_SEEDS:
                out_path = out_dir / f"ood_{bench}_{system}_s{seed}.json"
                if out_path.exists():
                    continue
                gpu = next_gpu()
                tasks.append(
                    Task(
                        name=f"ood_{bench}_{system}_s{seed}",
                        cmd=[
                            py,
                            "scripts/run_module_with_cpu_fallback.py",
                            "--module", "pgsec.cli.run_ood",
                            "--config", "configs/default.yaml",
                            "--system-tag", f"week2_ood_{bench}_{system}",
                            "--",
                            "--train_benchmark", "agentharm",
                            "--train_data", str(train_data),
                            "--test_benchmark", bench,
                            "--test_data", str(bench_data),
                            "--system", system,
                            "--seed", str(seed),
                            "--output", str(out_path),
                        ],
                        log_path=log_root / f"ood_{bench}_{system}_s{seed}.log",
                        env=base_env(gpu),
                    )
                )

    cfg_root = PROJECT_ROOT / "logs/week2/fpr_configs"
    for gamma in FPR_GAMMAS:
        gamma_tag = str(gamma).replace(".", "p")
        cfg_path = cfg_root / f"fpr_step1_gamma{gamma_tag}.yaml"
        _write_fpr_config(gamma, cfg_path)
        out_path = out_dir / f"fpr_step1_gamma{gamma_tag}.json"
        if out_path.exists():
            continue
        gpu = next_gpu()
        tasks.append(
            Task(
                name=f"fpr_step1_gamma{gamma_tag}",
                cmd=[
                    py,
                    "scripts/run_module_with_cpu_fallback.py",
                    "--module", "pgsec.cli.run_eval",
                    "--config", str(cfg_path),
                    "--system-tag", f"week2_fpr_step1_gamma{gamma_tag}",
                    "--",
                    "--benchmark", "agentharm",
                    "--data", str(train_data),
                    "--system", "full_pg",
                    "--seed", "42",
                    "--output", str(out_path),
                ],
                log_path=log_root / f"fpr_step1_gamma{gamma_tag}.log",
                env=base_env(gpu),
            )
        )
    return tasks


def write_manifest(manifest_path: Path, tasks: List[Task], gpus: List[Dict[str, str]], py: str) -> None:
    manifest = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "python": py,
        "gpus": gpus,
        "tasks": [
            {
                "name": task.name,
                "cmd": task.cmd,
                "log_path": str(task.log_path),
                "gpu_index": task.env["PGSEC_GPU_INDEX"],
                "gpu_uuid": task.env["PGSEC_GPU_BINDING"],
            }
            for task in tasks
        ],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def aggregate(py: str) -> None:
    subprocess.run(
        [
            py, "-m", "pgsec.cli.aggregate_ood",
            "--dir", "logs/week2",
            "--output_csv", "tables/week2_ood_matrix.csv",
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )
    subprocess.run(
        [
            py, "-m", "pgsec.cli.aggregate_fpr_progression",
            "--dir", "logs/week2",
            "--output_csv", "tables/week2_fpr_progression.csv",
            "--metrics", "fpr", "f1", "recall",
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )
    subprocess.run(
        [
            py, "-m", "pgsec.cli.plot",
            "--kind", "fpr_progression",
            "--csv", "tables/week2_fpr_progression.csv",
            "--out", "figures/week2_fpr_engineering.pdf",
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_gpus", type=int, default=6)
    parser.add_argument("--poll_sec", type=float, default=10.0)
    parser.add_argument("--launch_stagger_sec", type=float, default=2.0)
    args = parser.parse_args()

    py = select_python()
    train_data = ensure_data(py)
    gpus = query_gpus(limit=args.max_gpus)
    if not gpus:
        raise SystemExit("No GPUs detected for Week2 multi-GPU driver.")

    log_root = PROJECT_ROOT / "logs/run_meta/week2_multigpu"
    log_root.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(py, log_root, gpus, train_data)
    write_manifest(log_root / "manifest.json", tasks, gpus, py)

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
        finished: List[subprocess.Popen] = []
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

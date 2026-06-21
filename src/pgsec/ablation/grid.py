"""Ablation grid driver (paper §4.5.4 — 8 axes)."""
from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import yaml

from pgsec.utils.io import load_yaml, write_jsonl

log = logging.getLogger(__name__)


@dataclass
class AblationCell:
    axis_name: str
    axis_value: Any
    seed: int
    fixed_params: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "axis": self.axis_name,
            "value": self.axis_value,
            "seed": self.seed,
            "fixed": self.fixed_params,
            "metrics": self.metrics,
        }


class AblationRunner:
    """Runs an ablation axis defined in configs/ablation/*.yaml.

    Each cell calls `runner_fn(axis_value, seed, fixed_params) -> metrics_dict`.
    Outputs to logs/ablation/{axis_name}_{value}_s{seed}.json
    """

    def __init__(self, config_path: Path, output_root: Path,
                 seeds: Sequence[int] = (42, 1337, 2024, 7, 99)):
        self.cfg = load_yaml(config_path)
        self.output_root = Path(output_root)
        self.seeds = list(seeds)

    def run(self, runner_fn: Callable[[Any, int, Dict[str, Any]], Dict[str, float]]):
        axis = self.cfg["axis_name"]
        values = self.cfg["values"]
        fixed = self.cfg.get("fixed_params", {})
        self.output_root.mkdir(parents=True, exist_ok=True)
        out_file = self.output_root / f"{axis}.jsonl"
        cells: List[AblationCell] = []
        for value in values:
            for seed in self.seeds:
                log.info("Ablation %s=%s seed=%s", axis, value, seed)
                metrics = runner_fn(value, seed, fixed)
                cell = AblationCell(axis_name=axis, axis_value=value, seed=seed,
                                    fixed_params=fixed, metrics=metrics)
                cells.append(cell)
        write_jsonl(out_file, [c.to_dict() for c in cells])
        return cells

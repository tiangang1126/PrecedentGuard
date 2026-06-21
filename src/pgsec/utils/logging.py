"""Structured logging with JSON option (for experiment tracking)."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Optional


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": record.created,
            "level": record.levelname,
            "name": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str = "INFO", json_format: bool = False,
                  log_file: Optional[Path] = None) -> None:
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    h = logging.StreamHandler(sys.stdout)
    fmt = JsonFormatter() if json_format else logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s :: %(message)s")
    h.setFormatter(fmt)
    root.addHandler(h)

    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)

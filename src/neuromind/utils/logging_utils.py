"""Structured console logging and append-only JSONL metrics streaming."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any


def get_logger(name: str = "neuromind", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


class JsonlMetricsLogger:
    """Append structured metric records to a JSONL file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.start_time = time.time()

    def log(self, record: dict[str, Any]) -> None:
        payload = {
            "timestamp": round(time.time(), 3),
            "elapsed_sec": round(time.time() - self.start_time, 2),
            **record,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

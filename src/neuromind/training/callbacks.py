"""Training callbacks: early stopping and CSV/JSONL metric history export."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


class EarlyStopping:
    """Stop training if validation loss fails to improve for `patience` evals."""

    def __init__(self, patience: int = 0, min_delta: float = 1e-4) -> None:
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_loss = float("inf")
        self.bad_evals = 0

    def step(self, val_loss: float) -> tuple[bool, bool]:
        """Return `(is_best, should_stop)`."""
        if val_loss < (self.best_loss - self.min_delta):
            self.best_loss = val_loss
            self.bad_evals = 0
            return True, False
        self.bad_evals += 1
        should_stop = self.patience > 0 and self.bad_evals >= self.patience
        return False, should_stop


class CsvHistoryWriter:
    """Append step metrics to a CSV file for lightweight curve inspection."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fieldnames: list[str] | None = None

    def write(self, row: dict[str, Any]) -> None:
        exists = self.path.exists()
        if self._fieldnames is None:
            self._fieldnames = list(row.keys())
        with self.path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames, extrasaction="ignore")
            if not exists:
                writer.writeheader()
            writer.writerow(row)

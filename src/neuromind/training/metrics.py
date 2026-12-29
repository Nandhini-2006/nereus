"""Training metric helpers: safe perplexity, running averages, throughput."""

from __future__ import annotations

import math


def safe_perplexity(loss: float) -> float:
    """Convert cross-entropy loss to perplexity without overflow."""
    if not math.isfinite(loss):
        return float("inf")
    return math.exp(min(loss, 20.0))


class RunningAverage:
    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / self.count if self.count > 0 else 0.0

    def reset(self) -> None:
        self.total = 0.0
        self.count = 0

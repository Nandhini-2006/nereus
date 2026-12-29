"""Data helpers for reading corpus summaries, training logs, and evaluation reports in Streamlit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from neuromind.utils.io_utils import read_json, read_jsonl


def load_corpus_stats(stats_path: str | Path = "data/processed/corpus_stats.json") -> dict[str, Any]:
    p = Path(stats_path)
    return read_json(p) if p.exists() else {}


def load_training_curves(log_dir: str | Path = "artifacts/logs") -> dict[str, pd.DataFrame]:
    d = Path(log_dir)
    curves: dict[str, pd.DataFrame] = {}
    if not d.exists():
        return curves
    for path in sorted(d.glob("*.jsonl")):
        rows = read_jsonl(path)
        if rows:
            curves[path.stem] = pd.DataFrame(rows)
    return curves


def load_eval_reports(report_dir: str | Path = "artifacts/reports") -> list[tuple[str, dict[str, Any]]]:
    d = Path(report_dir)
    reports: list[tuple[str, dict[str, Any]]] = []
    if not d.exists():
        return reports
    for path in sorted(d.glob("*.json")):
        try:
            reports.append((path.stem, read_json(path)))
        except Exception:
            continue
    return reports

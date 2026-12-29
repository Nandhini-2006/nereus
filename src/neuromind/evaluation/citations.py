"""Citation correctness checker: validity, fabricated references, and coverage."""

from __future__ import annotations

import re
from typing import Any

from neuromind.schemas import Citation

_CITE_RE = re.compile(r"\[(\d+)\]")


def extract_citation_indices(text: str) -> list[int]:
    return [int(m) for m in _CITE_RE.findall(text)]


def evaluate_citations(answer: str, citations: list[Citation]) -> dict[str, Any]:
    """Verify inline `[k]` citations correspond to real retrieved citation entries."""
    mentioned = extract_citation_indices(answer)
    valid_ids = {c.index for c in citations}

    if not mentioned:
        return {
            "mentioned_count": 0,
            "valid_count": 0,
            "fabricated_indices": [],
            "citation_precision": 0.0,
            "source_coverage": 0.0,
        }

    valid = [m for m in mentioned if m in valid_ids]
    fabricated = sorted({m for m in mentioned if m not in valid_ids})
    precision = len(valid) / len(mentioned)
    coverage = len(set(valid)) / max(1, len(valid_ids))

    return {
        "mentioned_count": len(mentioned),
        "valid_count": len(valid),
        "fabricated_indices": fabricated,
        "citation_precision": round(precision, 4),
        "source_coverage": round(coverage, 4),
    }

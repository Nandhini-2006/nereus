"""Hallucination risk analysis combining unsupported claims, fabricated cites, and overconfidence."""

from __future__ import annotations

import re
from typing import Any

from neuromind.evaluation.citations import evaluate_citations
from neuromind.evaluation.factuality import compute_factual_consistency
from neuromind.schemas import Citation, RetrievedPassage

_ABSOLUTIST_RE = re.compile(
    r"\b(guaranteed cure|100% effective|always cures|definitely proves|zero risk|never fails)\b",
    re.IGNORECASE,
)


def analyze_hallucinations(
    answer: str,
    passages: list[RetrievedPassage],
    citations: list[Citation],
    support_threshold: float = 0.30,
    warn_threshold: float = 0.40,
) -> dict[str, Any]:
    fact = compute_factual_consistency(answer, passages, support_threshold=support_threshold)
    cite = evaluate_citations(answer, citations)
    absolutist_hits = _ABSOLUTIST_RE.findall(answer)

    unsupported_rate = 1.0 - fact["consistency_score"] if fact["num_claims"] > 0 else 0.0
    flags: list[str] = []
    if cite["fabricated_indices"]:
        flags.append(f"Fabricated citation indices detected: {cite['fabricated_indices']}")
    if unsupported_rate >= warn_threshold and fact["num_claims"] > 0:
        flags.append(f"High unsupported-claim rate ({unsupported_rate:.0%})")
    if absolutist_hits:
        flags.append(f"Overconfident medical wording detected: {sorted(set(absolutist_hits))}")

    risk_level = "low"
    if cite["fabricated_indices"] or unsupported_rate >= 0.60 or absolutist_hits:
        risk_level = "high"
    elif unsupported_rate >= warn_threshold:
        risk_level = "medium"

    return {
        "risk_level": risk_level,
        "unsupported_claim_rate": round(unsupported_rate, 4),
        "consistency_score": fact["consistency_score"],
        "citation_precision": cite["citation_precision"],
        "fabricated_indices": cite["fabricated_indices"],
        "absolutist_terms": sorted(set(absolutist_hits)),
        "unsupported_claims": fact["unsupported_claims"],
        "flags": flags,
    }

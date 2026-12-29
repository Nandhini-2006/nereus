"""Heuristic factual consistency scoring against retrieved reference passages."""

from __future__ import annotations

import re
from typing import Any

from neuromind.schemas import RetrievedPassage

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "may", "will", "into", "such",
    "than", "then", "also", "been", "more", "most", "other", "both", "between",
    "used", "using", "about", "which", "their", "these", "those", "does", "only",
}
_TOK_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")


def _content_tokens(text: str) -> set[str]:
    return {t for t in _TOK_RE.findall(text.lower()) if len(t) > 2 and t not in _STOPWORDS}


def split_claims(answer: str) -> list[str]:
    cleaned = re.sub(r"\[\d+\]", "", answer)
    cleaned = re.sub(r"\([^)]*evidence[^)]*\)", "", cleaned, flags=re.IGNORECASE)
    parts = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    claims: list[str] = []
    for p in parts:
        p = p.strip(" -•*\t")
        if len(p.split()) >= 4:
            claims.append(p)
    return claims


def compute_factual_consistency(
    answer: str,
    passages: list[RetrievedPassage],
    support_threshold: float = 0.30,
) -> dict[str, Any]:
    """Measure fraction of answer claims supported by lexical overlap with retrieved context."""
    claims = split_claims(answer)
    if not claims:
        return {
            "num_claims": 0,
            "supported_claims": 0,
            "consistency_score": 0.0,
            "unsupported_claims": [],
        }
    if not passages:
        return {
            "num_claims": len(claims),
            "supported_claims": 0,
            "consistency_score": 0.0,
            "unsupported_claims": claims,
        }

    ctx_tokens = _content_tokens(" ".join(p.chunk.text for p in passages))
    supported = 0
    unsupported: list[str] = []

    for claim in claims:
        c_toks = _content_tokens(claim)
        if not c_toks:
            supported += 1
            continue
        overlap = len(c_toks & ctx_tokens) / len(c_toks)
        if overlap >= support_threshold:
            supported += 1
        else:
            unsupported.append(claim)

    return {
        "num_claims": len(claims),
        "supported_claims": supported,
        "consistency_score": round(supported / len(claims), 4),
        "unsupported_claims": unsupported,
        "method": "lexical_overlap_heuristic",
    }


def compute_nli_consistency(
    answer: str,
    passages: list[RetrievedPassage],
    nli_model_name: str = "cross-encoder/nli-deberta-v3-small",
) -> dict[str, Any]:
    """Optional NLI-based claim verification against retrieved passages.

    If `sentence-transformers` or the NLI checkpoint is unavailable offline, returns
    an explicit `status="nli_unavailable"` flag rather than pretending NLI ran.
    """
    claims = split_claims(answer)
    if not claims or not passages:
        return {"status": "empty_input", "num_claims": len(claims), "entailed_rate": None}
    try:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(nli_model_name, device="cpu")
        evidence = " ".join(p.chunk.text for p in passages[:3])[:1800]
        pairs = [(evidence, claim) for claim in claims]
        scores = model.predict(pairs)
        # DeBERTa NLI CrossEncoder label order: [contradiction, entailment, neutral]
        entailed = sum(1 for row in scores if int(row.argmax()) == 1)
        contradicted = sum(1 for row in scores if int(row.argmax()) == 0)
        return {
            "status": "ok",
            "method": f"nli:{nli_model_name}",
            "num_claims": len(claims),
            "entailed_claims": entailed,
            "contradicted_claims": contradicted,
            "entailed_rate": round(entailed / len(claims), 4),
        }
    except Exception as exc:
        return {"status": "nli_unavailable", "reason": str(exc), "entailed_rate": None}

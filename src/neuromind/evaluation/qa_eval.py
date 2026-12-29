"""Medical QA accuracy scoring: keyword recall, token F1, ROUGE-L, exact match."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from neuromind.schemas import QAExample

_WORD_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")


def _normalize_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def token_f1(prediction: str, reference: str) -> float:
    pred_toks = _normalize_tokens(prediction)
    ref_toks = _normalize_tokens(reference)
    if not pred_toks or not ref_toks:
        return 0.0
    common = sum((Counter(pred_toks) & Counter(ref_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(pred_toks)
    rec = common / len(ref_toks)
    return 2.0 * prec * rec / (prec + rec)


def rouge_l_f1(prediction: str, reference: str) -> float:
    a = _normalize_tokens(prediction)
    b = _normalize_tokens(reference)
    if not a or not b:
        return 0.0
    # Dynamic programming LCS (bounded for fast CPU eval)
    a = a[:200]
    b = b[:200]
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        curr = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, start=1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    prec = lcs / len(a)
    rec = lcs / len(b)
    return 2.0 * prec * rec / (prec + rec)


def keyword_recall(prediction: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    lower = prediction.lower()
    hits = sum(1 for kw in keywords if kw.lower() in lower)
    return hits / len(keywords)


def score_qa_prediction(prediction: str, example: QAExample) -> dict[str, Any]:
    kw_rec = keyword_recall(prediction, example.expected_keywords)
    f1 = token_f1(prediction, example.reference_answer)
    rl = rouge_l_f1(prediction, example.reference_answer)
    exact = float(prediction.strip().lower() == example.reference_answer.strip().lower())
    return {
        "qa_id": example.qa_id,
        "disease": example.disease,
        "evidence_level": example.evidence_level,
        "keyword_recall": round(kw_rec, 4),
        "token_f1": round(f1, 4),
        "rouge_l": round(rl, 4),
        "exact_match": exact,
    }

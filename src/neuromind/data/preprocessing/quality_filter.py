"""Document quality filters (length, character composition, basic validity)."""

from __future__ import annotations

from neuromind.schemas import DocumentRecord


def compute_alpha_ratio(text: str) -> float:
    if not text:
        return 0.0
    non_space = [c for c in text if not c.isspace()]
    if not non_space:
        return 0.0
    alpha = sum(1 for c in non_space if c.isalpha())
    return alpha / len(non_space)


def filter_documents(
    docs: list[DocumentRecord],
    min_chars: int = 120,
    max_chars: int = 12000,
    min_alpha_ratio: float = 0.65,
) -> tuple[list[DocumentRecord], dict[str, int]]:
    """Filter out noisy, too-short, or non-textual records and return drop counts."""
    kept: list[DocumentRecord] = []
    stats = {"too_short": 0, "low_alpha": 0, "truncated": 0, "kept": 0}

    for doc in docs:
        text = doc.text.strip()
        if len(text) < min_chars:
            stats["too_short"] += 1
            continue
        if compute_alpha_ratio(text) < min_alpha_ratio:
            stats["low_alpha"] += 1
            continue
        if len(text) > max_chars:
            doc.text = text[:max_chars].rsplit(" ", 1)[0].strip()
            stats["truncated"] += 1
        kept.append(doc)
        stats["kept"] += 1

    return kept, stats

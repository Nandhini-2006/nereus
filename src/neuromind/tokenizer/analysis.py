"""Tokenizer fertility and neurological medical terminology fragmentation analysis."""

from __future__ import annotations

from typing import Any

from neuromind.tokenizer.wrapper import NeuroTokenizer

DEFAULT_NEURO_TERMS: tuple[str, ...] = (
    "Alzheimer's disease",
    "Parkinson's disease",
    "amyloid-beta",
    "alpha-synuclein",
    "hyperphosphorylated tau",
    "substantia nigra",
    "levodopa",
    "status epilepticus",
    "demyelination",
    "oligoclonal bands",
    "frontotemporal dementia",
    "amyotrophic lateral sclerosis",
    "riluzole",
    "huntingtin",
    "cerebrovascular",
    "thrombolysis",
    "tenecteplase",
    "neurofibrillary tangles",
    "bradykinesia",
    "electroencephalography",
)


def analyze_tokenizer(
    tokenizer: NeuroTokenizer,
    sample_texts: list[str] | None = None,
    terms: tuple[str, ...] = DEFAULT_NEURO_TERMS,
) -> dict[str, Any]:
    """Compute token-per-word fertility and subword splits for medical terminology."""
    term_splits: dict[str, list[str]] = {}
    total_term_tokens = 0
    for term in terms:
        ids = tokenizer.encode(term)
        pieces = [tokenizer.token_to_str(i) for i in ids]
        term_splits[term] = pieces
        total_term_tokens += len(ids)

    avg_tokens_per_word = 0.0
    if sample_texts:
        total_words = sum(max(1, len(t.split())) for t in sample_texts)
        total_toks = sum(len(tokenizer.encode(t)) for t in sample_texts)
        avg_tokens_per_word = total_toks / max(1, total_words)

    return {
        "vocab_size": tokenizer.vocab_size,
        "avg_tokens_per_neuro_term": round(total_term_tokens / max(1, len(terms)), 2),
        "avg_tokens_per_word": round(avg_tokens_per_word, 3),
        "term_splits": term_splits,
    }

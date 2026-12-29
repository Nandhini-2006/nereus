"""Lightweight pure-Python BM25 lexical scorer and Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")


def tokenize_lexical(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Scorer:
    """Zero-dependency BM25 Okapi scorer for hybrid neurological term matching."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize_lexical(t) for t in texts]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avg_dl = sum(self.doc_lens) / max(1, len(self.doc_lens))
        self.tfs = [Counter(toks) for toks in self.doc_tokens]

        df: Counter[str] = Counter()
        for tf in self.tfs:
            for term in tf:
                df[term] += 1
        n_docs = len(texts)
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        q_terms = tokenize_lexical(query)
        scores = [0.0] * len(self.doc_tokens)
        for i, tf in enumerate(self.tfs):
            dl = self.doc_lens[i]
            norm = self.k1 * (1.0 - self.b + self.b * dl / max(self.avg_dl, 1e-6))
            s = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                s += self.idf.get(term, 0.0) * (f * (self.k1 + 1.0)) / (f + norm)
            scores[i] = s
        return scores


def reciprocal_rank_fusion(
    dense_results: list[tuple[int, float]],
    lexical_results: list[tuple[int, float]],
    k: int = 60,
    dense_weight: float = 0.65,
    lexical_weight: float = 0.35,
) -> list[tuple[int, float, float, float]]:
    """Fuse dense and lexical ranked lists into `(idx, fused_score, dense_score, lex_score)`."""
    dense_map = {idx: (rank, sc) for rank, (idx, sc) in enumerate(dense_results, start=1)}
    lex_map = {idx: (rank, sc) for rank, (idx, sc) in enumerate(lexical_results, start=1)}
    all_ids = set(dense_map) | set(lex_map)

    fused: list[tuple[int, float, float, float]] = []
    for idx in all_ids:
        score = 0.0
        d_sc = 0.0
        l_sc = 0.0
        if idx in dense_map:
            r, d_sc = dense_map[idx]
            score += dense_weight * (1.0 / (k + r))
        if idx in lex_map:
            r, l_sc = lex_map[idx]
            score += lexical_weight * (1.0 / (k + r))
        fused.append((idx, score, d_sc, l_sc))
    fused.sort(key=lambda x: x[1], reverse=True)
    return fused

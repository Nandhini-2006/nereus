"""Memory-compact, disk-cacheable BM25 Okapi scorer and Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")


def tokenize_lexical(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Scorer:
    """Compact integer-indexed BM25 scorer with disk persistence (no raw token lists kept)."""

    def __init__(self, texts: list[str] | None = None, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.vocab: dict[str, int] = {}
        self.idf: dict[int, float] = {}
        self.doc_lens: list[int] = []
        self.avg_dl: float = 1.0
        # Inverted postings: term_id -> list of (doc_idx, term_freq) (vastly smaller than per-doc Counter)
        self.postings: dict[int, list[tuple[int, int]]] = {}
        if texts is not None:
            self._build(texts)

    def _build(self, texts: list[str]) -> None:
        n_docs = len(texts)
        self.doc_lens = [0] * n_docs
        df: Counter[int] = Counter()

        for doc_idx, text in enumerate(texts):
            toks = tokenize_lexical(text)
            self.doc_lens[doc_idx] = len(toks)
            counts = Counter(toks)
            for term, freq in counts.items():
                tid = self.vocab.get(term)
                if tid is None:
                    tid = len(self.vocab)
                    self.vocab[term] = tid
                self.postings.setdefault(tid, []).append((doc_idx, freq))
                df[tid] += 1

        self.avg_dl = sum(self.doc_lens) / max(1, n_docs)
        self.idf = {
            tid: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for tid, freq in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        scores = [0.0] * len(self.doc_lens)
        for idx, val in self.score_indices(query, allowed_indices=None).items():
            scores[idx] = val
        return scores

    def score_indices(
        self,
        query: str,
        allowed_indices: set[int] | None = None,
    ) -> dict[int, float]:
        """Score matching docs via inverted postings (optionally restricted to `allowed_indices`)."""
        scores: dict[int, float] = {}
        q_terms = tokenize_lexical(query)
        avg = max(self.avg_dl, 1e-6)
        k1 = self.k1
        b = self.b

        for term in q_terms:
            tid = self.vocab.get(term)
            if tid is None:
                continue
            idf = self.idf.get(tid, 0.0)
            post_list = self.postings.get(tid)
            if not post_list:
                continue
            for doc_idx, freq in post_list:
                if allowed_indices is not None and doc_idx not in allowed_indices:
                    continue
                dl = self.doc_lens[doc_idx]
                norm = k1 * (1.0 - b + b * dl / avg)
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * (freq * (k1 + 1.0)) / (freq + norm)
        return scores

    def save(self, path: str | Path) -> Path:
        """Persist BM25 index safely as JSON (no pickle deserialization risk)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "vocab": self.vocab,
            "idf": {str(k): v for k, v in self.idf.items()},
            "doc_lens": self.doc_lens,
            "avg_dl": self.avg_dl,
            "postings": {str(k): v for k, v in self.postings.items()},
        }
        out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> BM25Scorer:
        """Load BM25 index safely from JSON."""
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        scorer = cls(texts=None, k1=float(state["k1"]), b=float(state["b"]))
        scorer.vocab = {k: int(v) for k, v in state["vocab"].items()}
        scorer.idf = {int(k): float(v) for k, v in state["idf"].items()}
        scorer.doc_lens = [int(x) for x in state["doc_lens"]]
        scorer.avg_dl = float(state["avg_dl"])
        scorer.postings = {
            int(k): [(int(d), int(f)) for d, f in v]
            for k, v in state["postings"].items()
        }
        return scorer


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

"""Independent NeuroRetriever combining FAISS dense search, cached BM25, and pre-filtering.

Fixes applied per project review:
- Bug 6: Applies disease/evidence filters BEFORE truncating top candidates, dynamically
  expanding FAISS search depth when a filter is active so filtered queries return up to `top_k`.
- Minor A: Persists and reloads compact inverted-index `bm25.pkl` to disk instead of
  rebuilding token lists on every startup.
"""

from __future__ import annotations

from pathlib import Path

from neuromind.rag.embeddings import TextEmbedder
from neuromind.rag.reranker import BM25Scorer, reciprocal_rank_fusion
from neuromind.rag.vector_store import FaissVectorStore
from neuromind.schemas import ChunkRecord, RetrievedPassage


class NeuroRetriever:
    """Retrieves grounded neurological passages independently of any generator LLM."""

    def __init__(
        self,
        store: FaissVectorStore,
        embedder: TextEmbedder,
        bm25: BM25Scorer | None = None,
        use_hybrid_rrf: bool = True,
        rrf_k: int = 60,
        dense_weight: float = 0.65,
        lexical_weight: float = 0.35,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.use_hybrid_rrf = use_hybrid_rrf
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.lexical_weight = lexical_weight
        self.bm25 = bm25 if bm25 is not None else BM25Scorer([f"{c.title} {c.text}" for c in store.chunks])

    @classmethod
    def build_and_save(
        cls,
        chunks: list[ChunkRecord],
        index_dir: str | Path,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        index_type: str = "flat_ip",
        fallback_tfidf: bool = True,
    ) -> NeuroRetriever:
        texts = [f"{c.title}\n{c.text}" for c in chunks]
        embedder = TextEmbedder(
            model_name=model_name,
            device=device,
            fallback_tfidf=fallback_tfidf,
        )
        vecs = embedder.fit_and_encode(texts)
        store = FaissVectorStore.build(
            embeddings=vecs,
            chunks=chunks,
            index_type=index_type,
            embedder_backend=embedder.backend,
        )
        out = store.save(index_dir)
        embedder.save_state(out / "embedder.pkl")
        bm25 = BM25Scorer(texts)
        bm25.save(out / "bm25.pkl")
        return cls(store=store, embedder=embedder, bm25=bm25)

    @classmethod
    def load(
        cls,
        index_dir: str | Path,
        device: str = "cpu",
        use_hybrid_rrf: bool = True,
    ) -> NeuroRetriever:
        d = Path(index_dir)
        store = FaissVectorStore.load(d)
        embedder = TextEmbedder.load_state(d / "embedder.pkl", device=device)
        bm25_path = d / "bm25.pkl"
        if bm25_path.exists():
            bm25 = BM25Scorer.load(bm25_path)
        else:
            bm25 = BM25Scorer([f"{c.title} {c.text}" for c in store.chunks])
            bm25.save(bm25_path)
        return cls(store=store, embedder=embedder, bm25=bm25, use_hybrid_rrf=use_hybrid_rrf)

    def _allowed_indices(
        self,
        disease_filter: str | None = None,
        evidence_filter: list[str] | None = None,
    ) -> set[int] | None:
        has_disease = bool(disease_filter and disease_filter != "all")
        has_evidence = bool(evidence_filter)
        if not has_disease and not has_evidence:
            return None
        ev_set = set(evidence_filter) if evidence_filter else None
        allowed: set[int] = set()
        for idx, chunk in enumerate(self.store.chunks):
            if has_disease and disease_filter not in chunk.diseases:
                continue
            if ev_set is not None and chunk.evidence_level not in ev_set:
                continue
            allowed.add(idx)
        return allowed

    def _filtered_dense_search(
        self,
        q_vec,
        target_k: int,
        allowed: set[int] | None,
    ) -> list[tuple[int, float]]:
        n_total = len(self.store.chunks)
        if allowed is None:
            return self.store.search(q_vec, top_k=min(target_k, n_total))
        if not allowed:
            return []

        # Expand search depth geometrically until we gather enough matching candidates
        search_k = min(n_total, max(target_k * 8, 64))
        while True:
            raw_hits = self.store.search(q_vec, top_k=search_k)
            filtered = [(idx, sc) for idx, sc in raw_hits if idx in allowed]
            if len(filtered) >= target_k or search_k >= n_total:
                return filtered[:target_k]
            search_k = min(n_total, search_k * 4)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        disease_filter: str | None = None,
        evidence_filter: list[str] | None = None,
    ) -> list[RetrievedPassage]:
        if not self.store.chunks:
            return []
        allowed = self._allowed_indices(disease_filter=disease_filter, evidence_filter=evidence_filter)
        if allowed is not None and not allowed:
            return []

        target_cands = max(candidate_k, top_k * 3)
        q_vec = self.embedder.encode([query])[0]
        dense_hits = self._filtered_dense_search(q_vec, target_k=target_cands, allowed=allowed)

        if self.use_hybrid_rrf:
            lex_map = self.bm25.score_indices(query, allowed_indices=allowed)
            ranked_lex = sorted(
                ((i, s) for i, s in lex_map.items() if s > 0.0),
                key=lambda x: x[1],
                reverse=True,
            )[:target_cands]
            fused = reciprocal_rank_fusion(
                dense_hits,
                ranked_lex,
                k=self.rrf_k,
                dense_weight=self.dense_weight,
                lexical_weight=self.lexical_weight,
            )
        else:
            fused = [(idx, sc, sc, 0.0) for idx, sc in dense_hits]

        results: list[RetrievedPassage] = []
        for idx, fused_sc, d_sc, l_sc in fused:
            if allowed is not None and idx not in allowed:
                continue
            chunk = self.store.chunks[idx]
            results.append(
                RetrievedPassage(
                    rank=len(results) + 1,
                    score=fused_sc,
                    dense_score=d_sc,
                    lexical_score=l_sc,
                    chunk=chunk,
                )
            )
            if len(results) >= top_k:
                break
        return results

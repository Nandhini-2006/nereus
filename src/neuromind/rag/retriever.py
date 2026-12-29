"""Independent NeuroRetriever combining FAISS dense search, BM25, and metadata filters."""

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
        self.bm25 = BM25Scorer([f"{c.title} {c.text}" for c in store.chunks])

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
        return cls(store=store, embedder=embedder)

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
        return cls(store=store, embedder=embedder, use_hybrid_rrf=use_hybrid_rrf)

    def _passes_filter(
        self,
        chunk: ChunkRecord,
        disease_filter: str | None = None,
        evidence_filter: list[str] | None = None,
    ) -> bool:
        if disease_filter and disease_filter != "all":
            if disease_filter not in chunk.diseases:
                return False
        if evidence_filter:
            if chunk.evidence_level not in evidence_filter:
                return False
        return True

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
        q_vec = self.embedder.encode([query])[0]
        dense_hits = self.store.search(q_vec, top_k=max(candidate_k, top_k * 3))

        if self.use_hybrid_rrf:
            lex_scores = self.bm25.score_all(query)
            ranked_lex = sorted(
                ((i, s) for i, s in enumerate(lex_scores) if s > 0.0),
                key=lambda x: x[1],
                reverse=True,
            )[: max(candidate_k, top_k * 3)]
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
            chunk = self.store.chunks[idx]
            if not self._passes_filter(chunk, disease_filter=disease_filter, evidence_filter=evidence_filter):
                continue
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

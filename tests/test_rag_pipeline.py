from neuromind.rag import NeuroRetriever, RAGPipeline, chunk_documents


def test_rag_chunk_build_search_and_filter(tmp_path, seed_docs):
    chunks = chunk_documents(seed_docs, chunk_size_words=90, chunk_overlap_words=20, min_chunk_words=15)
    assert len(chunks) >= len(seed_docs)

    index_dir = tmp_path / "rag_index"
    retriever = NeuroRetriever.build_and_save(
        chunks=chunks,
        index_dir=index_dir,
        model_name="nonexistent-offline-model-trigger-fallback",
        device="cpu",
        fallback_tfidf=True,
    )
    reloaded = NeuroRetriever.load(index_dir, device="cpu", use_hybrid_rrf=True)
    hits = reloaded.retrieve("alpha-synuclein Lewy bodies substantia nigra", top_k=3)
    assert len(hits) == 3
    assert "parkinsons" in hits[0].chunk.diseases

    filtered = reloaded.retrieve("treatment", top_k=3, disease_filter="stroke")
    assert filtered
    assert all("stroke" in h.chunk.diseases for h in filtered)

    pipe = RAGPipeline(retriever)
    out = pipe.query("What causes Huntington's disease?", top_k=2)
    assert len(out["citations"]) == 2
    assert "[1]" in out["extractive_answer"]

    # Bug 6 & Security: pickle-free BM25/embedder persistence & pre-filtered retrieval
    assert (index_dir / "bm25.json").exists()
    assert (index_dir / "embedder_meta.json").exists()
    assert not list(index_dir.glob("*.pkl")), "Unexpected pickle file found in RAG index!"
    rare_hits = reloaded.retrieve("neurological disorder", top_k=2, disease_filter="alzheimers")
    assert len(rare_hits) == 2
    assert all("alzheimers" in h.chunk.diseases for h in rare_hits)

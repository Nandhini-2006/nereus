"""Build and save the decoupled FAISS RAG index from processed corpus + local PDFs."""

from __future__ import annotations

import argparse
import json

from neuromind.config import load_yaml
from neuromind.rag import NeuroRetriever, chunk_documents
from neuromind.rag.loaders import load_rag_documents
from neuromind.utils.logging_utils import get_logger

logger = get_logger("scripts.build_rag_index")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build NeuroMind FAISS RAG index.")
    parser.add_argument("--config", default="configs/rag/default_rag.yaml")
    parser.add_argument("--corpus", default=None)
    parser.add_argument("--index-dir", default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    corpus_path = args.corpus or cfg.get("corpus_jsonl", "data/processed/corpus.jsonl")
    index_dir = args.index_dir or cfg.get("index_dir", "data/rag_index")
    pdf_dir = cfg.get("pdf_dir", "data/raw/pdfs")

    docs = load_rag_documents(corpus_jsonl=corpus_path, pdf_dir=pdf_dir)
    if not docs:
        raise ValueError(f"No documents found at {corpus_path} or {pdf_dir}")

    ch_cfg = cfg.get("chunking", {})
    chunks = chunk_documents(
        docs,
        strategy=str(ch_cfg.get("strategy", "section_sliding")),
        chunk_size_words=int(ch_cfg.get("chunk_size_words", 180)),
        chunk_overlap_words=int(ch_cfg.get("chunk_overlap_words", 40)),
        min_chunk_words=int(ch_cfg.get("min_chunk_words", 20)),
    )
    emb_cfg = cfg.get("embeddings", {})
    vs_cfg = cfg.get("vector_store", {})

    retriever = NeuroRetriever.build_and_save(
        chunks=chunks,
        index_dir=index_dir,
        model_name=str(emb_cfg.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")),
        device=str(emb_cfg.get("device", "cpu")),
        index_type=str(vs_cfg.get("index_type", "flat_ip")),
        fallback_tfidf=bool(emb_cfg.get("fallback_tfidf", True)),
    )
    print(json.dumps({"num_docs": len(docs), "num_chunks": len(chunks), **retriever.store.meta}, indent=2))


if __name__ == "__main__":
    main()

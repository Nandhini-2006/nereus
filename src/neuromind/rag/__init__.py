"""Decoupled Retrieval-Augmented Generation (RAG) subsystem using FAISS + hybrid BM25 RRF."""

from neuromind.rag.chunking import chunk_documents
from neuromind.rag.embeddings import TextEmbedder
from neuromind.rag.grounding import build_citations, build_grounded_context, format_rag_prompt
from neuromind.rag.pipeline import RAGPipeline
from neuromind.rag.retriever import NeuroRetriever
from neuromind.rag.vector_store import FaissVectorStore

__all__ = [
    "FaissVectorStore",
    "NeuroRetriever",
    "RAGPipeline",
    "TextEmbedder",
    "build_citations",
    "build_grounded_context",
    "chunk_documents",
    "format_rag_prompt",
]

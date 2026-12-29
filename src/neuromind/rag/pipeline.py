"""High-level decoupled RAGPipeline orchestrating retrieval and context grounding."""

from __future__ import annotations

from pathlib import Path

from neuromind.rag.grounding import (
    build_citations,
    build_extractive_answer,
    build_grounded_context,
    format_rag_prompt,
    summarize_evidence_mix,
)
from neuromind.rag.retriever import NeuroRetriever
from neuromind.schemas import Citation, RetrievedPassage


class RAGPipeline:
    """Wraps NeuroRetriever to produce citations, grounded prompts, or retrieval-only answers."""

    def __init__(self, retriever: NeuroRetriever, max_context_chars: int = 3200) -> None:
        self.retriever = retriever
        self.max_context_chars = max_context_chars

    @classmethod
    def from_index_dir(cls, index_dir: str | Path, device: str = "cpu", use_hybrid_rrf: bool = True) -> RAGPipeline:
        return cls(NeuroRetriever.load(index_dir, device=device, use_hybrid_rrf=use_hybrid_rrf))

    def query(
        self,
        question: str,
        top_k: int = 5,
        disease_filter: str | None = None,
        evidence_filter: list[str] | None = None,
    ) -> dict[str, str | list[RetrievedPassage] | list[Citation]]:
        passages = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            disease_filter=disease_filter,
            evidence_filter=evidence_filter,
        )
        citations = build_citations(passages)
        context = build_grounded_context(passages, max_chars=self.max_context_chars)
        return {
            "passages": passages,
            "citations": citations,
            "context": context,
            "prompt": format_rag_prompt(question, context),
            "extractive_answer": build_extractive_answer(question, passages),
            "evidence_summary": summarize_evidence_mix(passages),
        }

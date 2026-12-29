"""Core typed data schemas shared across ingestion, RAG, evaluation, and UI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class DocumentRecord:
    """Normalized neurological literature document with provenance metadata."""

    doc_id: str
    title: str
    text: str
    source: str                           # pubmed | pmc | medlineplus | local_pdf | seed_corpus
    url: str = ""
    pmid: str = ""
    pmcid: str = ""
    doi: str = ""
    authors: list[str] = field(default_factory=list)
    journal: str = ""
    year: int | None = None
    pub_types: list[str] = field(default_factory=list)
    diseases: list[str] = field(default_factory=list)
    evidence_level: str = "uncertain"
    evidence_rationale: str = ""
    split: str = ""
    license: str = "unknown"
    content_hash: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocumentRecord:
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in allowed}
        return cls(**filtered)


@dataclass
class ChunkRecord:
    """Indexed passage chunk linked back to its parent DocumentRecord."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    title: str
    source: str
    url: str = ""
    pmid: str = ""
    year: int | None = None
    diseases: list[str] = field(default_factory=list)
    evidence_level: str = "uncertain"
    section: str = "body"
    word_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChunkRecord:
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in allowed}
        return cls(**filtered)


@dataclass
class RetrievedPassage:
    """Single passage returned by the decoupled retriever."""

    rank: int
    score: float
    dense_score: float
    lexical_score: float
    chunk: ChunkRecord

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "score": round(self.score, 6),
            "dense_score": round(self.dense_score, 6),
            "lexical_score": round(self.lexical_score, 6),
            "chunk": self.chunk.to_dict(),
        }


@dataclass
class Citation:
    """Formatted citation displayed alongside generated answers."""

    index: int
    doc_id: str
    title: str
    source: str
    url: str = ""
    pmid: str = ""
    year: int | None = None
    evidence_level: str = "uncertain"
    snippet: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QAExample:
    """Evaluation question-answer pair tied to neurological knowledge."""

    qa_id: str
    question: str
    reference_answer: str
    disease: str
    expected_keywords: list[str] = field(default_factory=list)
    source_doc_ids: list[str] = field(default_factory=list)
    evidence_level: str = "established"
    difficulty: str = "basic"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QAExample:
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in allowed}
        return cls(**filtered)


@dataclass
class GenerationResult:
    """Structured output returned by NeuroMindEngine."""

    query: str
    answer: str
    mode: str                             # llm_only | rag_only | llm_plus_rag
    model_name: str
    citations: list[Citation] = field(default_factory=list)
    passages: list[RetrievedPassage] = field(default_factory=list)
    evidence_summary: str = ""
    latency_ms: float = 0.0
    tokens_generated: int = 0
    disclaimer: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "mode": self.mode,
            "model_name": self.model_name,
            "citations": [c.to_dict() for c in self.citations],
            "passages": [p.to_dict() for p in self.passages],
            "evidence_summary": self.evidence_summary,
            "latency_ms": round(self.latency_ms, 2),
            "tokens_generated": self.tokens_generated,
            "disclaimer": self.disclaimer,
            "warnings": list(self.warnings),
        }

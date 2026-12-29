"""Loaders combining processed JSONL literature corpora with local PDF/TXT/MD papers."""

from __future__ import annotations

from pathlib import Path

from neuromind.data.preprocessing import DiseaseTagger, classify_evidence_level, clean_medical_text
from neuromind.data.sources.local_pdf import LocalPdfFetcher
from neuromind.schemas import DocumentRecord
from neuromind.utils.io_utils import read_jsonl


def load_rag_documents(
    corpus_jsonl: str | Path | None = None,
    pdf_dir: str | Path | None = None,
) -> list[DocumentRecord]:
    docs: list[DocumentRecord] = []
    if corpus_jsonl and Path(corpus_jsonl).exists():
        for row in read_jsonl(corpus_jsonl):
            docs.append(DocumentRecord.from_dict(row))
    if pdf_dir and Path(pdf_dir).exists():
        tagger = DiseaseTagger()
        for doc in LocalPdfFetcher().load_directory(pdf_dir):
            doc.text = clean_medical_text(doc.text)
            tagger.tag_document(doc)
            doc.evidence_level, doc.evidence_rationale = classify_evidence_level(doc)
            docs.append(doc)
    return docs

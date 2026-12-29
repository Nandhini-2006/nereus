"""Section-aware and sliding-window document chunking with provenance preservation."""

from __future__ import annotations

import re

from neuromind.schemas import ChunkRecord, DocumentRecord

_SECTION_SPLIT_RE = re.compile(r"\n(?=[A-Z][A-Za-z0-9 /-]{2,40}:)")


def _sliding_windows(words: list[str], chunk_size: int, overlap: int) -> list[list[str]]:
    if not words:
        return []
    step = max(1, chunk_size - overlap)
    windows: list[list[str]] = []
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_size]
        if piece:
            windows.append(piece)
        if start + chunk_size >= len(words):
            break
    return windows


def chunk_documents(
    docs: list[DocumentRecord],
    strategy: str = "section_sliding",
    chunk_size_words: int = 180,
    chunk_overlap_words: int = 40,
    min_chunk_words: int = 20,
) -> list[ChunkRecord]:
    """Split documents into overlapping chunks keeping title, URL, PMID, and evidence tier."""
    chunks: list[ChunkRecord] = []
    for doc in docs:
        sections: list[tuple[str, str]]
        if strategy == "section_sliding":
            parts = [p.strip() for p in _SECTION_SPLIT_RE.split(doc.text) if p.strip()]
            sections = []
            for p in parts:
                if ":" in p.split("\n", 1)[0] and len(p.split(":", 1)[0]) <= 40:
                    head, body = p.split(":", 1)
                    sections.append((head.strip().lower(), body.strip()))
                else:
                    sections.append(("body", p))
        else:
            sections = [("body", doc.text)]

        idx = 0
        for sec_name, sec_text in sections:
            words = sec_text.split()
            for win in _sliding_windows(words, chunk_size=chunk_size_words, overlap=chunk_overlap_words):
                if len(win) < min_chunk_words and len(words) >= min_chunk_words:
                    continue
                chunk_text = " ".join(win).strip()
                if not chunk_text:
                    continue
                chunks.append(
                    ChunkRecord(
                        chunk_id=f"{doc.doc_id}__c{idx:03d}",
                        doc_id=doc.doc_id,
                        chunk_index=idx,
                        text=chunk_text,
                        title=doc.title,
                        source=doc.source,
                        url=doc.url,
                        pmid=doc.pmid,
                        year=doc.year,
                        diseases=list(doc.diseases),
                        evidence_level=doc.evidence_level,
                        section=sec_name,
                        word_count=len(win),
                    )
                )
                idx += 1
    return chunks

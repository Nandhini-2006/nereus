"""End-to-end corpus builder: raw records -> cleaned, filtered, deduped, tagged JSONL."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from neuromind.data.preprocessing import (
    DiseaseTagger,
    classify_evidence_level,
    clean_medical_text,
    deduplicate_documents,
    filter_documents,
)
from neuromind.schemas import DocumentRecord
from neuromind.utils.io_utils import read_jsonl, write_json, write_jsonl
from neuromind.utils.logging_utils import get_logger

logger = get_logger("neuromind.corpus_builder")


class CorpusBuilder:
    """Normalizes raw neurological records into a provenance-tracked corpus."""

    def __init__(
        self,
        tagger: DiseaseTagger | None = None,
        min_chars: int = 120,
        max_chars: int = 12000,
        min_alpha_ratio: float = 0.65,
        dedup_jaccard_threshold: float = 0.85,
    ) -> None:
        self.tagger = tagger or DiseaseTagger()
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.min_alpha_ratio = min_alpha_ratio
        self.dedup_jaccard_threshold = dedup_jaccard_threshold

    def process(self, raw_docs: list[DocumentRecord]) -> tuple[list[DocumentRecord], dict[str, Any]]:
        logger.info("Cleaning %d raw records...", len(raw_docs))
        cleaned: list[DocumentRecord] = []
        for idx, doc in enumerate(raw_docs, start=1):
            doc.title = clean_medical_text(doc.title)
            doc.text = clean_medical_text(doc.text)
            cleaned.append(doc)
            if idx % 50000 == 0:
                logger.info("  cleaned %d/%d", idx, len(raw_docs))

        filtered, filter_stats = filter_documents(
            cleaned,
            min_chars=self.min_chars,
            max_chars=self.max_chars,
            min_alpha_ratio=self.min_alpha_ratio,
        )
        logger.info("Filtered: %d kept (dropped %d); deduplicating...", len(filtered), len(cleaned) - len(filtered))
        deduped, dropped_dups = deduplicate_documents(
            filtered,
            jaccard_threshold=self.dedup_jaccard_threshold,
        )
        logger.info("Deduplicated: %d unique (%d duplicates removed); tagging...", len(deduped), dropped_dups)

        disease_counts: Counter[str] = Counter()
        evidence_counts: Counter[str] = Counter()
        source_counts: Counter[str] = Counter()

        for idx, doc in enumerate(deduped, start=1):
            self.tagger.tag_document(doc)
            level, rationale = classify_evidence_level(doc)
            doc.evidence_level = level
            doc.evidence_rationale = rationale
            for d in doc.diseases:
                disease_counts[d] += 1
            evidence_counts[doc.evidence_level] += 1
            source_counts[doc.source] += 1
            if idx % 50000 == 0:
                logger.info("  tagged %d/%d", idx, len(deduped))

        summary = {
            "raw_count": len(raw_docs),
            "after_filter": len(filtered),
            "duplicates_removed": dropped_dups,
            "final_count": len(deduped),
            "total_chars": sum(len(d.text) for d in deduped),
            "total_words": sum(len(d.text.split()) for d in deduped),
            "filter_stats": filter_stats,
            "by_disease": dict(disease_counts.most_common()),
            "by_evidence_level": dict(evidence_counts.most_common()),
            "by_source": dict(source_counts.most_common()),
        }
        return deduped, summary

    def build_from_jsonl(
        self,
        raw_paths: list[str | Path],
        output_jsonl: str | Path,
        stats_json: str | Path | None = None,
    ) -> tuple[list[DocumentRecord], dict[str, Any]]:
        raw_docs: list[DocumentRecord] = []
        for p in raw_paths:
            for row in read_jsonl(p):
                raw_docs.append(DocumentRecord.from_dict(row))
        logger.info("Loaded %d raw records from %d file(s)", len(raw_docs), len(raw_paths))

        processed, summary = self.process(raw_docs)
        write_jsonl((d.to_dict() for d in processed), output_jsonl)
        if stats_json is not None:
            write_json(summary, stats_json)
        logger.info(
            "Saved %d processed documents (%d words) to %s",
            summary["final_count"],
            summary["total_words"],
            output_jsonl,
        )
        return processed, summary

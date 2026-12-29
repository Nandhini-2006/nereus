"""Multi-label neurological disease tagger driven by `configs/data/diseases.yaml`."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from neuromind.config import load_yaml
from neuromind.constants import DEFAULT_DISEASES_CONFIG
from neuromind.schemas import DocumentRecord


class DiseaseTagger:
    """Assigns one or more neurological disease keys to documents or queries."""

    def __init__(self, diseases_cfg: dict[str, Any] | None = None) -> None:
        if diseases_cfg is None:
            raw = load_yaml(DEFAULT_DISEASES_CONFIG)
            diseases_cfg = raw.get("diseases", {})
        self.diseases_cfg = diseases_cfg
        self._patterns: dict[str, re.Pattern[str]] = {}
        for key, entry in diseases_cfg.items():
            terms = list(entry.get("synonyms", []))
            display = entry.get("display_name", "")
            if display:
                terms.append(display)
            escaped = sorted({re.escape(t.lower()) for t in terms if t}, key=len, reverse=True)
            if escaped:
                self._patterns[key] = re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE)

    @classmethod
    def from_yaml(cls, path: str | Path) -> DiseaseTagger:
        raw = load_yaml(path)
        return cls(raw.get("diseases", {}))

    def tag_text(self, text: str) -> list[str]:
        matched: list[str] = []
        for key, pattern in self._patterns.items():
            if pattern.search(text):
                matched.append(key)
        return matched

    def tag_document(self, doc: DocumentRecord) -> DocumentRecord:
        combined = f"{doc.title}\n{doc.text}"
        detected = self.tag_text(combined)
        merged = list(dict.fromkeys([*doc.diseases, *detected]))
        doc.diseases = merged
        return doc

    def mask_diseases(self, text: str, replacement: str = "[DISEASE]") -> str:
        """Replace disease names and registry synonyms so classifiers cannot shortcut on keywords."""
        if not text:
            return text
        if not hasattr(self, "_mask_pattern"):
            all_terms: list[str] = []
            for key, entry in self.diseases_cfg.items():
                all_terms.append(key.replace("_", " "))
                display = entry.get("display_name", "")
                if display:
                    all_terms.append(display)
                all_terms.extend(entry.get("synonyms", []))
            escaped = sorted({re.escape(t.lower()) for t in all_terms if t and len(t) >= 3}, key=len, reverse=True)
            # Also mask short core acronyms like 'als', 'ad', 'ms', 'tia' strictly on word boundaries
            short_terms = [re.escape(t.lower()) for entry in self.diseases_cfg.values() for t in entry.get("synonyms", []) if 2 <= len(t) < 3]
            combined = sorted(set(escaped + short_terms), key=len, reverse=True)
            self._mask_pattern = re.compile(r"\b(?:" + "|".join(combined) + r")\b", re.IGNORECASE)
        return self._mask_pattern.sub(replacement, text)

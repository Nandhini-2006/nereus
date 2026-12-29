"""MedlinePlus (NIH/NLM) Web Service XML fetcher for patient-friendly established info."""

from __future__ import annotations

import re

from neuromind.data.sources.base import AbstractSourceFetcher
from neuromind.data.sources.xml_safe import safe_fromstring
from neuromind.schemas import DocumentRecord

_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(text: str) -> str:
    return " ".join(_TAG_RE.sub(" ", text).split())


def parse_medlineplus_xml(xml_text: str, disease_hint: str = "") -> list[DocumentRecord]:
    root = safe_fromstring(xml_text)
    docs: list[DocumentRecord] = []
    for idx, doc in enumerate(root.findall(".//document")):
        url = doc.attrib.get("url", "").strip()
        title = ""
        summary = ""
        for content in doc.findall("content"):
            name = content.attrib.get("name", "")
            raw = "".join(content.itertext())
            cleaned = _strip_html(raw)
            if name == "title":
                title = cleaned
            elif name == "FullSummary":
                summary = cleaned
        if not summary:
            continue
        docs.append(
            DocumentRecord(
                doc_id=f"medlineplus_{disease_hint or 'neuro'}_{idx}",
                title=title or f"MedlinePlus topic: {disease_hint}",
                text=summary,
                source="medlineplus",
                url=url,
                journal="MedlinePlus (NIH / NLM)",
                pub_types=["Patient Education", "Clinical Overview"],
                diseases=[disease_hint] if disease_hint else [],
                license="Public domain (U.S. National Library of Medicine)",
            )
        )
    return docs


class MedlinePlusFetcher(AbstractSourceFetcher):
    """Fetch public-domain neurological topic summaries from MedlinePlus."""

    source_name = "medlineplus"

    def __init__(
        self,
        base_url: str = "https://wsearch.nlm.nih.gov/ws/query",
        rate_limit_seconds: float = 0.5,
        timeout_seconds: int = 20,
    ) -> None:
        super().__init__(rate_limit_seconds=rate_limit_seconds, timeout_seconds=timeout_seconds)
        self.base_url = base_url

    def fetch_disease(self, disease_key: str, query: str, max_records: int) -> list[DocumentRecord]:
        resp = self._get(
            self.base_url,
            params={"db": "healthTopics", "term": query, "retmax": max_records},
        )
        return parse_medlineplus_xml(resp.text, disease_hint=disease_key)

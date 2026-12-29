"""PubMed Central Open Access XML fetcher for full-text/structured excerpts."""

from __future__ import annotations

from typing import Any

from neuromind.data.sources.base import AbstractSourceFetcher
from neuromind.data.sources.xml_safe import safe_fromstring
from neuromind.schemas import DocumentRecord


def parse_pmc_xml(xml_text: str, disease_hint: str = "", max_chars: int = 8000) -> list[DocumentRecord]:
    """Parse PMC efetch XML articles safely using defusedxml into DocumentRecord objects."""
    root = safe_fromstring(xml_text)
    records: list[DocumentRecord] = []
    for art in root.findall(".//article"):
        pmcid = ""
        pmid = ""
        doi = ""
        for aid in art.findall(".//article-meta/article-id"):
            t = (aid.attrib.get("pub-id-type") or "").lower()
            val = (aid.text or "").strip()
            if t in ("pmc", "pmcid", "pmc-uid") and val:
                pmcid = val if val.upper().startswith("PMC") else f"PMC{val}"
            elif t == "pmid":
                pmid = val
            elif t == "doi":
                doi = val

        title_el = art.find(".//article-meta/title-group/article-title")
        title = "".join(title_el.itertext()).strip() if title_el is not None else ""

        sections: list[str] = []
        for ab in art.findall(".//article-meta/abstract"):
            txt = " ".join("".join(ab.itertext()).split())
            if txt:
                sections.append(f"Abstract: {txt}")
        for sec in art.findall(".//body/sec"):
            sec_title = (sec.findtext("title") or "").strip()
            paragraphs = [" ".join("".join(p.itertext()).split()) for p in sec.findall("p")]
            body_txt = "\n".join(p for p in paragraphs if p)
            if body_txt:
                sections.append(f"{sec_title}: {body_txt}" if sec_title else body_txt)

        full_text = "\n\n".join(sections)[:max_chars].strip()
        if not full_text or not pmcid:
            continue

        year_str = (art.findtext(".//article-meta/pub-date/year") or "").strip()
        year = int(year_str) if year_str.isdigit() else None
        journal = (art.findtext(".//journal-meta/journal-title-group/journal-title") or "").strip()

        records.append(
            DocumentRecord(
                doc_id=f"pmc_{pmcid}",
                title=title,
                text=full_text,
                source="pmc",
                url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
                pmid=pmid,
                pmcid=pmcid,
                doi=doi,
                journal=journal,
                year=year,
                diseases=[disease_hint] if disease_hint else [],
                license="PMC Open Access (verify article-level CC license)",
            )
        )
    return records


class PMCFetcher(AbstractSourceFetcher):
    """Fetch open-access full-text articles from PubMed Central with batching & pagination."""

    source_name = "pmc"

    def __init__(
        self,
        base_url: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils",
        rate_limit_seconds: float = 0.45,
        timeout_seconds: int = 60,
        batch_size: int = 20,
        max_article_chars: int = 32000,
        year_from: int | None = None,
        year_to: int | None = None,
    ) -> None:
        super().__init__(rate_limit_seconds=rate_limit_seconds, timeout_seconds=timeout_seconds)
        self.base_url = base_url.rstrip("/")
        self.batch_size = max(1, min(batch_size, 50))
        self.max_article_chars = int(max_article_chars)
        self.year_from = year_from
        self.year_to = year_to

    def fetch_disease(self, disease_key: str, query: str, max_records: int) -> list[DocumentRecord]:
        term = f"({query}) AND open access[filter]"
        if self.year_from or self.year_to:
            y0 = self.year_from or 2000
            y1 = self.year_to or 2026
            term = f"{term} AND ({y0}:{y1}[dp])"

        cap = min(int(max_records), 9999)
        ids: list[str] = []
        retstart = 0
        while len(ids) < cap and retstart < cap:
            params: dict[str, Any] = {
                "db": "pmc",
                "term": term,
                "retstart": retstart,
                "retmax": min(1000, cap - retstart),
                "retmode": "json",
                "sort": "relevance",
            }
            resp = self._get(f"{self.base_url}/esearch.fcgi", params=params)
            esearch = resp.json().get("esearchresult", {})
            batch = list(esearch.get("idlist", []))
            if not batch:
                break
            ids.extend(batch)
            total_avail = int(esearch.get("count", 0) or 0)
            retstart += len(batch)
            if retstart >= total_avail:
                break

        ids = ids[:cap]
        if not ids:
            return []

        records: list[DocumentRecord] = []
        for start in range(0, len(ids), self.batch_size):
            batch_ids = ids[start : start + self.batch_size]
            try:
                fetch_resp = self._get(
                    f"{self.base_url}/efetch.fcgi",
                    params={"db": "pmc", "id": ",".join(batch_ids), "retmode": "xml"},
                )
                records.extend(
                    parse_pmc_xml(
                        fetch_resp.text,
                        disease_hint=disease_key,
                        max_chars=self.max_article_chars,
                    )
                )
            except Exception as exc:
                self.logger.warning(
                    "Skipping failed PMC batch %d..%d for %s: %s",
                    start,
                    start + len(batch_ids),
                    disease_key,
                    exc,
                )
        self.logger.info("Fetched %d PMC OA articles for %s", len(records), disease_key)
        return records

    def fetch_disease_stream(
        self,
        disease_key: str,
        query: str,
        max_records: int,
        on_batch,
    ) -> int:
        """Stream PMC OA full-text batches directly to `on_batch` without buffering all XML."""
        term = f"({query}) AND open access[filter]"
        if self.year_from or self.year_to:
            y0 = self.year_from or 2000
            y1 = self.year_to or 2026
            term = f"{term} AND ({y0}:{y1}[dp])"

        cap = min(int(max_records), 9999)
        ids: list[str] = []
        retstart = 0
        while len(ids) < cap and retstart < cap:
            params: dict[str, Any] = {
                "db": "pmc",
                "term": term,
                "retstart": retstart,
                "retmax": min(1000, cap - retstart),
                "retmode": "json",
                "sort": "relevance",
            }
            resp = self._get(f"{self.base_url}/esearch.fcgi", params=params)
            esearch = resp.json().get("esearchresult", {})
            batch = list(esearch.get("idlist", []))
            if not batch:
                break
            ids.extend(batch)
            total_avail = int(esearch.get("count", 0) or 0)
            retstart += len(batch)
            if retstart >= total_avail:
                break

        ids = ids[:cap]
        written = 0
        for start in range(0, len(ids), self.batch_size):
            batch_ids = ids[start : start + self.batch_size]
            try:
                fetch_resp = self._get(
                    f"{self.base_url}/efetch.fcgi",
                    params={"db": "pmc", "id": ",".join(batch_ids), "retmode": "xml"},
                )
                parsed = parse_pmc_xml(
                    fetch_resp.text,
                    disease_hint=disease_key,
                    max_chars=self.max_article_chars,
                )
                on_batch(parsed)
                written += len(parsed)
            except Exception as exc:
                self.logger.warning(
                    "Skipping failed PMC batch %d..%d for %s: %s",
                    start,
                    start + len(batch_ids),
                    disease_key,
                    exc,
                )
        self.logger.info("Streamed %d PMC OA articles for %s", written, disease_key)
        return written

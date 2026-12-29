"""PubMed E-utilities fetcher (esearch + efetch XML parser) with full attribution."""

from __future__ import annotations

from typing import Any

from neuromind.data.sources.base import AbstractSourceFetcher
from neuromind.data.sources.xml_safe import safe_fromstring
from neuromind.schemas import DocumentRecord


def parse_pubmed_xml(xml_text: str, disease_hint: str = "") -> list[DocumentRecord]:
    """Parse PubMed efetch XML safely using defusedxml into normalized DocumentRecord items."""
    root = safe_fromstring(xml_text)
    records: list[DocumentRecord] = []

    for article in root.findall(".//PubmedArticle"):
        pmid = (article.findtext(".//MedlineCitation/PMID") or "").strip()
        title_el = article.find(".//Article/ArticleTitle")
        title = "".join(title_el.itertext()).strip() if title_el is not None else ""

        abstract_parts: list[str] = []
        for ab in article.findall(".//Article/Abstract/AbstractText"):
            label = ab.attrib.get("Label", "").strip()
            txt = "".join(ab.itertext()).strip()
            if txt:
                abstract_parts.append(f"{label}: {txt}" if label else txt)
        abstract = "\n".join(abstract_parts).strip()
        if not abstract or not pmid:
            continue

        authors: list[str] = []
        for au in article.findall(".//Article/AuthorList/Author"):
            last = (au.findtext("LastName") or "").strip()
            fore = (au.findtext("ForeName") or "").strip()
            collective = (au.findtext("CollectiveName") or "").strip()
            if last or fore:
                authors.append(f"{fore} {last}".strip())
            elif collective:
                authors.append(collective)

        journal = (article.findtext(".//Article/Journal/Title") or "").strip()
        year_text = (
            article.findtext(".//Article/Journal/JournalIssue/PubDate/Year")
            or article.findtext(".//Article/Journal/JournalIssue/PubDate/MedlineDate")
            or ""
        )
        year = None
        for token in year_text.replace("-", " ").split():
            if token.isdigit() and len(token) == 4:
                year = int(token)
                break

        doi = ""
        pmcid = ""
        for aid in article.findall(".//PubmedData/ArticleIdList/ArticleId"):
            id_type = aid.attrib.get("IdType", "")
            val = (aid.text or "").strip()
            if id_type == "doi":
                doi = val
            elif id_type == "pmc":
                pmcid = val

        pub_types = [
            (pt.text or "").strip()
            for pt in article.findall(".//Article/PublicationTypeList/PublicationType")
            if (pt.text or "").strip()
        ]
        mesh_terms = [
            (mh.text or "").strip()
            for mh in article.findall(".//MedlineCitation/MeshHeadingList/MeshHeading/DescriptorName")
            if (mh.text or "").strip()
        ]

        records.append(
            DocumentRecord(
                doc_id=f"pubmed_{pmid}",
                title=title,
                text=abstract,
                source="pubmed",
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                pmid=pmid,
                pmcid=pmcid,
                doi=doi,
                authors=authors[:12],
                journal=journal,
                year=year,
                pub_types=pub_types,
                diseases=[disease_hint] if disease_hint else [],
                license="PubMed abstract (fair research use; cite original authors)",
                metadata={"mesh_terms": mesh_terms[:20]},
            )
        )
    return records


class PubMedFetcher(AbstractSourceFetcher):
    """Fetch abstracts from NCBI PubMed E-utilities with year-window slicing & streaming."""

    source_name = "pubmed"

    def __init__(
        self,
        base_url: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils",
        rate_limit_seconds: float = 0.35,
        timeout_seconds: int = 45,
        email: str = "",
        api_key: str = "",
        batch_size: int = 200,
        year_from: int | None = None,
        year_to: int | None = None,
        window_years: int = 4,
        sort: str = "relevance",
    ) -> None:
        effective_rate = min(rate_limit_seconds, 0.12) if api_key else rate_limit_seconds
        super().__init__(rate_limit_seconds=effective_rate, timeout_seconds=timeout_seconds)
        self.base_url = base_url.rstrip("/")
        self.email = email
        self.api_key = api_key
        self.batch_size = max(1, min(batch_size, 500))
        self.year_from = year_from
        self.year_to = year_to
        self.window_years = max(1, int(window_years))
        self.sort = sort

    def _base_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {"tool": "neuromind"}
        if self.email:
            params["email"] = self.email
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def search_pmids(
        self,
        query: str,
        max_records: int = 500,
        page_size: int = 5000,
    ) -> list[str]:
        """Paginate `esearch` via `retstart` (NCBI hard-caps a single query at 9,999)."""
        term = f"({query}) AND hasabstract[text]"
        if self.year_from or self.year_to:
            y0 = self.year_from or 1950
            y1 = self.year_to or 2026
            term = f"{term} AND ({y0}:{y1}[dp])"

        pmids: list[str] = []
        seen: set[str] = set()
        retstart = 0
        cap = min(int(max_records), 9999)

        while len(pmids) < cap and retstart < cap:
            req_max = min(page_size, cap - retstart)
            params = {
                **self._base_params(),
                "db": "pubmed",
                "term": term,
                "retstart": retstart,
                "retmax": req_max,
                "sort": self.sort,
                "retmode": "json",
            }
            resp = self._get(f"{self.base_url}/esearch.fcgi", params=params)
            esearch = resp.json().get("esearchresult", {})
            batch = list(esearch.get("idlist", []))
            if not batch:
                break
            for pid in batch:
                if pid not in seen:
                    seen.add(pid)
                    pmids.append(pid)
            total_avail = int(esearch.get("count", 0) or 0)
            retstart += len(batch)
            if retstart >= total_avail:
                break

        return pmids[:cap]

    def fetch_by_pmids(
        self,
        pmids: list[str],
        disease_hint: str = "",
        batch_size: int | None = None,
        on_batch=None,
    ) -> list[DocumentRecord]:
        bs = max(1, min(batch_size or self.batch_size, 500))
        results: list[DocumentRecord] = []
        for start in range(0, len(pmids), bs):
            batch = pmids[start : start + bs]
            params = {
                **self._base_params(),
                "db": "pubmed",
                "id": ",".join(batch),
                "retmode": "xml",
            }
            try:
                resp = self._get(f"{self.base_url}/efetch.fcgi", params=params)
                parsed = parse_pubmed_xml(resp.text, disease_hint=disease_hint)
                if on_batch is not None:
                    on_batch(parsed)
                else:
                    results.extend(parsed)
            except Exception as exc:
                self.logger.warning(
                    "Skipping failed PubMed batch %d..%d for %s: %s",
                    start,
                    start + len(batch),
                    disease_hint,
                    exc,
                )
        return results

    def fetch_disease_stream(
        self,
        disease_key: str,
        query: str,
        max_records: int,
        on_batch,
    ) -> int:
        """Stream fetched PubMed abstracts to `on_batch(docs)` using fine-grained year windows."""
        total_written = 0
        seen: set[str] = set()

        def _sink(batch: list[DocumentRecord]) -> None:
            nonlocal total_written
            on_batch(batch)
            total_written += len(batch)

        if max_records > 9999 and self.year_from and self.year_to and self.year_to >= self.year_from:
            orig_from, orig_to = self.year_from, self.year_to
            step = self.window_years
            self.logger.info(
                "Streaming PubMed for %s (target=%d, %d-%d in %d-yr windows)...",
                disease_key, max_records, orig_from, orig_to, step,
            )
            try:
                for y_hi in range(orig_to, orig_from - 1, -step):
                    if len(seen) >= max_records:
                        break
                    y_lo = max(orig_from, y_hi - step + 1)
                    self.year_from, self.year_to = y_lo, y_hi
                    remaining = max_records - len(seen)
                    slice_ids = self.search_pmids(query=query, max_records=remaining)
                    new_ids = [pid for pid in slice_ids if pid not in seen]
                    if not new_ids:
                        continue
                    seen.update(new_ids)
                    self.fetch_by_pmids(new_ids, disease_hint=disease_key, on_batch=_sink)
                    self.logger.info(
                        "  %s [%d-%d]: +%d PMIDs (cumulative=%d/%d, written=%d)",
                        disease_key, y_lo, y_hi, len(new_ids), len(seen), max_records, total_written,
                    )
            finally:
                self.year_from, self.year_to = orig_from, orig_to
            return total_written

        self.logger.info("Searching PubMed for %s (max=%d)...", disease_key, max_records)
        pmids = self.search_pmids(query=query, max_records=max_records)
        if not pmids:
            return 0
        self.fetch_by_pmids(pmids, disease_hint=disease_key, on_batch=_sink)
        self.logger.info("Streamed %d PubMed abstracts for %s", total_written, disease_key)
        return total_written

    def fetch_disease(self, disease_key: str, query: str, max_records: int) -> list[DocumentRecord]:
        collected: list[DocumentRecord] = []
        self.fetch_disease_stream(disease_key, query, max_records, on_batch=collected.extend)
        return collected[:max_records]

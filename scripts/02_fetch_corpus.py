"""Streaming, resumable neurological literature fetcher supporting 150,000+ documents.

Streams batches directly to JSONL (O(1) RAM) and saves progress per source/disease so
interrupted multi-minute runs can resume safely with `--resume`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neuromind.config import load_yaml
from neuromind.data.sources import (
    LocalPdfFetcher,
    MedlinePlusFetcher,
    PMCFetcher,
    PubMedFetcher,
    load_seed_corpus,
)
from neuromind.utils.io_utils import read_json, write_json
from neuromind.utils.logging_utils import get_logger

logger = get_logger("scripts.fetch_corpus")

_PROFILES: dict[str, dict[str, int]] = {
    "starter": {"pubmed": 500, "pmc": 50, "medlineplus": 20},
    "standard": {"pubmed": 2000, "pmc": 200, "medlineplus": 35},
    "large": {"pubmed": 5000, "pmc": 500, "medlineplus": 50},
    "xlarge": {"pubmed": 10000, "pmc": 1000, "medlineplus": 50},
    "150k": {"pubmed": 18000, "pmc": 700, "medlineplus": 50},
}


def _append_jsonl(handle, docs) -> int:
    count = 0
    for doc in docs:
        handle.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")
        count += 1
    handle.flush()
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream-fetch neurological disease literature.")
    parser.add_argument("--diseases-config", default="configs/data/diseases.yaml")
    parser.add_argument("--sources-config", default="configs/data/sources.yaml")
    parser.add_argument("--output", default="data/raw/fetched_corpus.jsonl")
    parser.add_argument(
        "--profile",
        choices=["smoke", "starter", "standard", "large", "xlarge", "150k"],
        default=None,
    )
    parser.add_argument("--max-per-disease", type=int, default=None, help="Override PubMed limit/disease.")
    parser.add_argument("--pmc-per-disease", type=int, default=None, help="Override PMC OA limit/disease.")
    parser.add_argument("--year-from", type=int, default=None)
    parser.add_argument("--year-to", type=int, default=None)
    parser.add_argument("--api-key", default=None, help="Optional free NCBI API key (10 req/sec).")
    parser.add_argument("--resume", action="store_true", help="Resume from fetch_progress.json.")
    parser.add_argument("--seed-only", action="store_true", help="Write offline starter seed corpus only.")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = out_path.with_suffix(".progress.json")

    completed: set[str] = set()
    total_written = 0
    if args.resume and progress_path.exists():
        state = read_json(progress_path)
        completed = set(state.get("completed", []))
        total_written = int(state.get("total_written", 0))
        logger.info("Resuming fetch: %d tasks already done (%d docs written)", len(completed), total_written)
        mode = "a"
    else:
        mode = "w"

    def _save_progress(task_id: str | None = None) -> None:
        if task_id:
            completed.add(task_id)
        write_json({"completed": sorted(completed), "total_written": total_written}, progress_path)

    with out_path.open(mode, encoding="utf-8") as fh:
        def _sink(batch) -> None:
            nonlocal total_written
            total_written += _append_jsonl(fh, batch)

        if args.seed_only or args.profile == "smoke":
            _sink(load_seed_corpus())
            _save_progress("seed_corpus")
            logger.info("Wrote %d starter documents to %s", total_written, out_path)
            return

        diseases_cfg = load_yaml(args.diseases_config).get("diseases", {})
        sources_cfg = load_yaml(args.sources_config).get("sources", {})
        prof = _PROFILES.get(args.profile, {}) if args.profile else {}

        if sources_cfg.get("seed_corpus", {}).get("enabled", True) and "seed_corpus" not in completed:
            _sink(load_seed_corpus())
            _save_progress("seed_corpus")

        pm_cfg = sources_cfg.get("pubmed", {})
        if pm_cfg.get("enabled", False):
            api_key = args.api_key if args.api_key is not None else str(pm_cfg.get("api_key", ""))
            fetcher = PubMedFetcher(
                base_url=pm_cfg.get("base_url", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"),
                rate_limit_seconds=float(pm_cfg.get("rate_limit_seconds", 0.35)),
                timeout_seconds=int(pm_cfg.get("timeout_seconds", 45)),
                email=str(pm_cfg.get("email", "")),
                api_key=api_key,
                batch_size=int(pm_cfg.get("batch_size", 200)),
                year_from=args.year_from or pm_cfg.get("year_from"),
                year_to=args.year_to or pm_cfg.get("year_to"),
                window_years=int(pm_cfg.get("window_years", 4)),
                sort=str(pm_cfg.get("sort", "relevance")),
            )
            limit = args.max_per_disease or prof.get("pubmed") or int(pm_cfg.get("max_per_disease", 18000))
            logger.info("PubMed target: %d/disease (%d ceiling)", limit, limit * len(diseases_cfg))
            for key, info in diseases_cfg.items():
                tid = f"pubmed:{key}"
                if tid in completed:
                    continue
                try:
                    fetcher.fetch_disease_stream(key, info["pubmed_query"], limit, on_batch=_sink)
                    _save_progress(tid)
                except Exception as exc:
                    logger.warning("PubMed fetch failed for %s: %s (re-run with --resume)", key, exc)

        pmc_cfg = sources_cfg.get("pmc", {})
        if pmc_cfg.get("enabled", False):
            pmc = PMCFetcher(
                base_url=pmc_cfg.get("base_url", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"),
                rate_limit_seconds=float(pmc_cfg.get("rate_limit_seconds", 0.40)),
                timeout_seconds=int(pmc_cfg.get("timeout_seconds", 60)),
                batch_size=int(pmc_cfg.get("batch_size", 20)),
                max_article_chars=int(pmc_cfg.get("max_article_chars", 32000)),
                year_from=args.year_from or pmc_cfg.get("year_from"),
                year_to=args.year_to or pmc_cfg.get("year_to"),
            )
            limit = args.pmc_per_disease or prof.get("pmc") or int(pmc_cfg.get("max_per_disease", 700))
            logger.info("PMC OA target: %d/disease (%d ceiling)", limit, limit * len(diseases_cfg))
            for key, info in diseases_cfg.items():
                tid = f"pmc:{key}"
                if tid in completed:
                    continue
                try:
                    pmc.fetch_disease_stream(key, info["pubmed_query"], limit, on_batch=_sink)
                    _save_progress(tid)
                except Exception as exc:
                    logger.warning("PMC fetch failed for %s: %s (re-run with --resume)", key, exc)

        mlp_cfg = sources_cfg.get("medlineplus", {})
        if mlp_cfg.get("enabled", False):
            mlp = MedlinePlusFetcher(
                base_url=mlp_cfg.get("base_url", "https://wsearch.nlm.nih.gov/ws/query"),
                rate_limit_seconds=float(mlp_cfg.get("rate_limit_seconds", 0.5)),
                timeout_seconds=int(mlp_cfg.get("timeout_seconds", 25)),
            )
            limit = prof.get("medlineplus") or int(mlp_cfg.get("max_per_disease", 50))
            for key, info in diseases_cfg.items():
                tid = f"medlineplus:{key}"
                if tid in completed:
                    continue
                try:
                    _sink(mlp.fetch_disease(key, info["display_name"], limit))
                    _save_progress(tid)
                except Exception as exc:
                    logger.warning("MedlinePlus fetch failed for %s: %s", key, exc)

        pdf_cfg = sources_cfg.get("local_pdfs", {})
        if pdf_cfg.get("enabled", False) and "local_pdfs" not in completed:
            _sink(LocalPdfFetcher().load_directory(pdf_cfg.get("directory", "data/raw/pdfs")))
            _save_progress("local_pdfs")

    logger.info("Finished streaming %d raw documents to %s", total_written, out_path)


if __name__ == "__main__":
    main()

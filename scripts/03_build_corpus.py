"""Clean, deduplicate, tag diseases/evidence, split train/val/test, and write QA benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from neuromind.config import load_yaml
from neuromind.data.builders import CorpusBuilder, build_qa_benchmark, stratified_split
from neuromind.data.preprocessing import DiseaseTagger
from neuromind.utils.io_utils import write_jsonl
from neuromind.utils.logging_utils import get_logger

logger = get_logger("scripts.build_corpus")


def main() -> None:
    parser = argparse.ArgumentParser(description="Process raw JSONL corpus into splits.")
    parser.add_argument("--input", nargs="+", default=["data/raw/fetched_corpus.jsonl"])
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--sources-config", default="configs/data/sources.yaml")
    parser.add_argument("--diseases-config", default="configs/data/diseases.yaml")
    parser.add_argument("--benchmark-out", default="data/benchmarks/neuro_qa.jsonl")
    args = parser.parse_args()

    prep = load_yaml(args.sources_config).get("preprocessing", {})
    tagger = DiseaseTagger.from_yaml(args.diseases_config)
    builder = CorpusBuilder(
        tagger=tagger,
        min_chars=int(prep.get("min_chars", 120)),
        max_chars=int(prep.get("max_chars", 12000)),
        min_alpha_ratio=float(prep.get("min_alpha_ratio", 0.65)),
        dedup_jaccard_threshold=float(prep.get("dedup_jaccard_threshold", 0.85)),
    )

    out_dir = Path(args.output_dir)
    docs, summary = builder.build_from_jsonl(
        raw_paths=args.input,
        output_jsonl=out_dir / "corpus.jsonl",
        stats_json=out_dir / "corpus_stats.json",
    )

    train, val, test = stratified_split(
        docs,
        train_ratio=float(prep.get("train_ratio", 0.80)),
        val_ratio=float(prep.get("val_ratio", 0.10)),
        test_ratio=float(prep.get("test_ratio", 0.10)),
        seed=int(prep.get("seed", 42)),
    )
    write_jsonl((d.to_dict() for d in train), out_dir / "train.jsonl")
    write_jsonl((d.to_dict() for d in val), out_dir / "val.jsonl")
    write_jsonl((d.to_dict() for d in test), out_dir / "test.jsonl")

    qa = build_qa_benchmark(args.benchmark_out)
    logger.info(
        "Splits written: train=%d val=%d test=%d | benchmark=%d QA items | final=%d",
        len(train),
        len(val),
        len(test),
        len(qa),
        summary["final_count"],
    )


if __name__ == "__main__":
    main()

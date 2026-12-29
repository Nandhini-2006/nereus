"""Train NeuroMind's custom Byte-Level BPE tokenizer and report medical term fertility."""

from __future__ import annotations

import argparse
import json

from neuromind.tokenizer import NeuroTokenizer, analyze_tokenizer, train_bpe_tokenizer
from neuromind.utils.io_utils import read_jsonl, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom neurological BPE tokenizer.")
    parser.add_argument("--input", nargs="+", default=["data/processed/train.jsonl"])
    parser.add_argument("--output-dir", default="artifacts/tokenizer")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()

    tok_file = train_bpe_tokenizer(
        input_jsonls=args.input,
        output_dir=args.output_dir,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )
    tok = NeuroTokenizer.load(tok_file)
    sample_texts = [str(r.get("text", "")) for r in read_jsonl(args.input[0])[:50]]
    analysis = analyze_tokenizer(tok, sample_texts=sample_texts)
    write_json(analysis, f"{args.output_dir}/fertility_analysis.json")
    print(json.dumps(
        {
            "vocab_size": analysis["vocab_size"],
            "avg_tokens_per_word": analysis["avg_tokens_per_word"],
            "avg_tokens_per_neuro_term": analysis["avg_tokens_per_neuro_term"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()

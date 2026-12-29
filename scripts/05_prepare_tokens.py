"""Pretokenize train/val/test JSONL splits into memory-mapped binary `.bin` shards."""

from __future__ import annotations

import argparse
import json

from neuromind.tokenizer import NeuroTokenizer, pretokenize_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretokenize processed splits to .bin shards.")
    parser.add_argument("--tokenizer-dir", default="artifacts/tokenizer")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--output-dir", default="data/tokenized")
    args = parser.parse_args()

    tok = NeuroTokenizer.load(args.tokenizer_dir)
    summary = pretokenize_splits(args.processed_dir, args.output_dir, tok)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

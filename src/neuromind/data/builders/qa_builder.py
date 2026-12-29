"""Builder for grounded neurological QA benchmark datasets."""

from __future__ import annotations

from pathlib import Path

from neuromind.data.sources.seed_corpus import load_seed_qa_benchmark
from neuromind.schemas import QAExample
from neuromind.utils.io_utils import write_jsonl


def build_qa_benchmark(output_path: str | Path) -> list[QAExample]:
    """Write the curated neurological QA evaluation benchmark to JSONL."""
    examples = load_seed_qa_benchmark()
    write_jsonl((ex.to_dict() for ex in examples), output_path)
    return examples

"""Streaming converter: processed JSONL splits -> binary token shards (`.bin`) in <50 MB RAM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from neuromind.tokenizer.wrapper import NeuroTokenizer
from neuromind.utils.io_utils import write_json
from neuromind.utils.logging_utils import get_logger

logger = get_logger("neuromind.tokenizer.pretokenize")


def pretokenize_jsonl_to_bin(
    jsonl_path: str | Path,
    output_bin: str | Path,
    tokenizer: NeuroTokenizer,
    dtype: str | None = None,
    flush_every_tokens: int = 250_000,
) -> dict[str, Any]:
    """Stream-encode a JSONL split directly into a memmap-ready binary shard."""
    resolved_dtype = dtype or ("uint16" if tokenizer.vocab_size <= 65535 else "uint32")
    np_dtype = np.uint16 if resolved_dtype == "uint16" else np.uint32

    src = Path(jsonl_path)
    out = Path(output_bin)
    out.parent.mkdir(parents=True, exist_ok=True)

    buf: list[int] = []
    num_docs = 0
    num_tokens = 0

    with src.open("r", encoding="utf-8") as fin, out.open("wb") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            title = str(row.get("title", ""))
            text = str(row.get("text", ""))
            if not text:
                continue
            buf.extend(tokenizer.encode_document(title=title, text=text))
            num_docs += 1
            if len(buf) >= flush_every_tokens:
                arr = np.asarray(buf, dtype=np_dtype)
                arr.tofile(fout)
                num_tokens += int(arr.size)
                buf.clear()

        if buf:
            arr = np.asarray(buf, dtype=np_dtype)
            arr.tofile(fout)
            num_tokens += int(arr.size)
            buf.clear()

    meta = {
        "source_jsonl": str(src),
        "output_bin": str(out),
        "num_docs": num_docs,
        "num_tokens": num_tokens,
        "dtype": resolved_dtype,
        "vocab_size": tokenizer.vocab_size,
        "file_bytes": int(out.stat().st_size),
    }
    logger.info("Pretokenized %d docs -> %d tokens (%s)", num_docs, num_tokens, out)
    return meta


def pretokenize_splits(
    processed_dir: str | Path,
    output_dir: str | Path,
    tokenizer: NeuroTokenizer,
) -> dict[str, Any]:
    """Pretokenize `train.jsonl`, `val.jsonl`, and `test.jsonl` if present."""
    proc = Path(processed_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        src = proc / f"{split}.jsonl"
        if not src.exists():
            continue
        meta = pretokenize_jsonl_to_bin(src, out / f"{split}.bin", tokenizer)
        summary[split] = meta
    write_json(summary, out / "meta.json")
    return summary

"""Train a domain-specific Byte-Level BPE tokenizer using streaming iteration (low RAM)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

from neuromind.constants import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, SPECIAL_TOKENS, UNK_TOKEN
from neuromind.utils.io_utils import write_json
from neuromind.utils.logging_utils import get_logger

logger = get_logger("neuromind.tokenizer.bpe_trainer")


def _stream_corpus_texts(
    jsonl_paths: list[str | Path],
    max_docs: int | None = None,
) -> tuple[Iterator[str], int]:
    """Stream text records lazily without materializing 150k+ documents in memory."""
    total_counted = 0
    for p in jsonl_paths:
        path = Path(p)
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    total_counted += 1
                    if max_docs is not None and total_counted >= max_docs:
                        break
        if max_docs is not None and total_counted >= max_docs:
            break

    def _gen() -> Iterator[str]:
        emitted = 0
        for p in jsonl_paths:
            path = Path(p)
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    title = str(row.get("title", "")).strip()
                    text = str(row.get("text", "")).strip()
                    if title and text:
                        yield f"{title}\n{text}"
                    elif text:
                        yield text
                    emitted += 1
                    if max_docs is not None and emitted >= max_docs:
                        return

    return _gen(), total_counted


def train_bpe_tokenizer(
    input_jsonls: list[str | Path],
    output_dir: str | Path,
    vocab_size: int = 8192,
    min_frequency: int = 2,
    special_tokens: tuple[str, ...] = SPECIAL_TOKENS,
    max_docs: int | None = None,
) -> Path:
    """Train and persist a byte-level BPE tokenizer with constant-memory streaming."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(special_tokens),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )

    text_iter, num_docs = _stream_corpus_texts(input_jsonls, max_docs=max_docs)
    if num_docs == 0:
        raise ValueError(f"No text found in input JSONLs: {input_jsonls}")

    logger.info(
        "Streaming ByteLevel BPE training on %d docs (target vocab_size=%d)...",
        num_docs,
        vocab_size,
    )
    tokenizer.train_from_iterator(text_iter, trainer=trainer, length=num_docs)

    bos_id = tokenizer.token_to_id(BOS_TOKEN)
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    tokenizer_file = out / "tokenizer.json"
    tokenizer.save(str(tokenizer_file))
    write_json(
        {
            "vocab_size": tokenizer.get_vocab_size(),
            "requested_vocab_size": vocab_size,
            "min_frequency": min_frequency,
            "pad_token": PAD_TOKEN,
            "bos_token": BOS_TOKEN,
            "eos_token": EOS_TOKEN,
            "unk_token": UNK_TOKEN,
            "bos_id": bos_id,
            "eos_id": eos_id,
            "special_tokens": list(special_tokens),
            "num_training_docs": num_docs,
        },
        out / "tokenizer_meta.json",
    )
    logger.info("Saved tokenizer (%d tokens) to %s", tokenizer.get_vocab_size(), tokenizer_file)
    return tokenizer_file

"""Unified wrapper around NeuroMind's custom `tokenizers` BPE tokenizer."""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer

from neuromind.constants import (
    A_TOKEN,
    BOS_TOKEN,
    CTX_TOKEN,
    DOC_END_TOKEN,
    DOC_START_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    Q_TOKEN,
    UNK_TOKEN,
)


class NeuroTokenizer:
    """Thin, ergonomic API for encoding, decoding, and querying special token IDs."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tok = tokenizer
        self.pad_id = self._require_id(PAD_TOKEN)
        self.bos_id = self._require_id(BOS_TOKEN)
        self.eos_id = self._require_id(EOS_TOKEN)
        self.unk_id = self._require_id(UNK_TOKEN)
        self.doc_start_id = self._require_id(DOC_START_TOKEN)
        self.doc_end_id = self._require_id(DOC_END_TOKEN)
        self.q_id = self._tok.token_to_id(Q_TOKEN)
        self.a_id = self._tok.token_to_id(A_TOKEN)
        self.ctx_id = self._tok.token_to_id(CTX_TOKEN)

    def _require_id(self, token: str) -> int:
        tid = self._tok.token_to_id(token)
        if tid is None:
            raise ValueError(f"Special token missing from tokenizer vocabulary: {token}")
        return int(tid)

    @classmethod
    def load(cls, path_or_dir: str | Path) -> NeuroTokenizer:
        p = Path(path_or_dir)
        tok_file = p / "tokenizer.json" if p.is_dir() else p
        if not tok_file.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {tok_file}")
        return cls(Tokenizer.from_file(str(tok_file)))

    @property
    def vocab_size(self) -> int:
        return int(self._tok.get_vocab_size())

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        ids = self._tok.encode(text).ids
        if add_bos:
            ids = [self.bos_id, *ids]
        if add_eos:
            ids = [*ids, self.eos_id]
        return ids

    def encode_document(self, title: str, text: str) -> list[int]:
        body = f"{title.strip()}\n{text.strip()}" if title.strip() else text.strip()
        return [self.doc_start_id, *self.encode(body), self.doc_end_id, self.eos_id]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def token_to_str(self, token_id: int) -> str:
        return self._tok.id_to_token(token_id) or ""

    def format_rag_prompt(self, question: str, context: str) -> str:
        return (
            f"{CTX_TOKEN}\n{context.strip()}\n"
            f"{Q_TOKEN}\n{question.strip()}\n"
            f"{A_TOKEN}\n"
        )

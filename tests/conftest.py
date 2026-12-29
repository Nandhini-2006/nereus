"""Shared pytest fixtures for NeuroMind tests."""

from __future__ import annotations

import pytest

from neuromind.data.builders import CorpusBuilder
from neuromind.data.sources.seed_corpus import load_seed_corpus
from neuromind.model.config import NeuroMindConfig


@pytest.fixture(scope="session")
def seed_docs():
    docs, _ = CorpusBuilder().process(load_seed_corpus())
    return docs


@pytest.fixture
def tiny_model_cfg() -> NeuroMindConfig:
    return NeuroMindConfig(
        name="tiny_test",
        vocab_size=256,
        max_seq_len=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_model=64,
        d_ff=128,
        dropout=0.0,
        attention_dropout=0.0,
        pos_encoding="rope",
        ffn_type="swiglu",
        norm_type="rmsnorm",
        tie_word_embeddings=True,
    )

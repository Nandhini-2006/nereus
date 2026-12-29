"""Model configuration dataclass and exact analytical parameter estimator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from neuromind.config import load_yaml


@dataclass
class NeuroMindConfig:
    """Configuration for the NeuroMind decoder-only Transformer."""

    name: str = "neuromind_small"
    vocab_size: int = 8192
    max_seq_len: int = 512
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 6
    d_model: int = 384
    d_ff: int = 1536
    dropout: float = 0.1
    attention_dropout: float = 0.1
    bias: bool = False
    norm_type: str = "rmsnorm"         # rmsnorm | layernorm
    norm_eps: float = 1e-5
    pos_encoding: str = "rope"         # rope | learned
    ffn_type: str = "gelu"             # gelu | swiglu
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True
    use_sdpa: bool = True
    gradient_checkpointing: bool = False
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.norm_type not in ("rmsnorm", "layernorm"):
            raise ValueError(f"Unsupported norm_type: {self.norm_type}")
        if self.pos_encoding not in ("rope", "learned"):
            raise ValueError(f"Unsupported pos_encoding: {self.pos_encoding}")
        if self.ffn_type not in ("gelu", "swiglu"):
            raise ValueError(f"Unsupported ffn_type: {self.ffn_type}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NeuroMindConfig:
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in allowed})

    @classmethod
    def from_yaml(cls, path: str | Path) -> NeuroMindConfig:
        return cls.from_dict(load_yaml(path))

    def estimate_params(self) -> int:
        """Analytically compute total trainable parameter count."""
        d = self.d_model
        kv_dim = self.head_dim * self.n_kv_heads
        tok_emb = self.vocab_size * d
        pos_emb = (self.max_seq_len * d) if self.pos_encoding == "learned" else 0
        lm_head = 0 if self.tie_word_embeddings else (self.vocab_size * d)

        attn_per_layer = d * d + 2 * d * kv_dim + d * d
        if self.bias:
            attn_per_layer += d + 2 * kv_dim + d

        if self.ffn_type == "swiglu":
            ffn_per_layer = 3 * d * self.d_ff
            if self.bias:
                ffn_per_layer += 2 * self.d_ff + d
        else:
            ffn_per_layer = 2 * d * self.d_ff
            if self.bias:
                ffn_per_layer += self.d_ff + d

        norm_mult = 1 if self.norm_type == "rmsnorm" else 2
        norms_per_layer = 2 * norm_mult * d
        final_norm = norm_mult * d

        return tok_emb + pos_emb + lm_head + self.n_layers * (attn_per_layer + ffn_per_layer + norms_per_layer) + final_norm

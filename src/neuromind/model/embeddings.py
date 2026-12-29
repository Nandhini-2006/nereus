"""Positional embeddings: Learned absolute embeddings and Rotary Position Embeddings (RoPE)."""

from __future__ import annotations

import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """Precomputed cosine/sine caches for Rotary Position Embeddings (Su et al., 2021)."""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        positions = torch.arange(seq_len, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.outer(positions, self.inv_freq)  # (T, head_dim / 2)
        emb = torch.cat((freqs, freqs), dim=-1)        # (T, head_dim)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        needed = offset + seq_len
        if needed > self.cos_cached.size(0):
            self._build_cache(needed)
        cos = self.cos_cached[offset:needed]  # (T, head_dim)
        sin = self.sin_cached[offset:needed]
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key tensors shaped `(B, H, T, D)`."""
    cos_u = cos.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
    sin_u = sin.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
    q_rot = (q * cos_u) + (_rotate_half(q) * sin_u)
    k_rot = (k * cos_u) + (_rotate_half(k) * sin_u)
    return q_rot, k_rot


class LearnedPositionalEmbedding(nn.Module):
    """Standard GPT-style learned absolute positional embedding table."""

    def __init__(self, max_seq_len: int, d_model: int) -> None:
        super().__init__()
        self.max_seq_len = max_seq_len
        self.emb = nn.Embedding(max_seq_len, d_model)

    def forward(self, seq_len: int, offset: int = 0, device: torch.device | None = None) -> torch.Tensor:
        if offset + seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {offset + seq_len} exceeds max_seq_len={self.max_seq_len}"
            )
        pos = torch.arange(offset, offset + seq_len, dtype=torch.long, device=device)
        return self.emb(pos)

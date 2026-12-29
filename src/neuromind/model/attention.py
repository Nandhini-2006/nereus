"""Causal Multi-Head Self-Attention with GQA support, RoPE, SDPA, and KV caching."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuromind.model.config import NeuroMindConfig
from neuromind.model.embeddings import RotaryEmbedding, apply_rope


class CausalSelfAttention(nn.Module):
    """Causal self-attention supporting both standard MHA and Grouped-Query Attention (GQA)."""

    def __init__(self, config: NeuroMindConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = config.head_dim
        self.d_model = config.d_model
        self.use_sdpa = config.use_sdpa
        self.use_rope = config.pos_encoding == "rope"

        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=config.bias)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=config.bias)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=config.bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=config.bias)

        self.attn_dropout_p = config.attention_dropout
        self.attn_dropout = nn.Dropout(config.attention_dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        if self.use_rope:
            self.rope = RotaryEmbedding(
                head_dim=self.head_dim,
                max_seq_len=config.max_seq_len,
                theta=config.rope_theta,
            )
        else:
            self.rope = None

        # Explicit lower-triangular mask buffer for manual attention fallback
        mask = torch.tril(torch.ones(config.max_seq_len, config.max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return x
        bsz, n_kv, seq_len, hd = x.shape
        return (
            x[:, :, None, :, :]
            .expand(bsz, n_kv, self.n_rep, seq_len, hd)
            .reshape(bsz, n_kv * self.n_rep, seq_len, hd)
        )

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, _ = x.shape
        offset = past_kv[0].size(2) if past_kv is not None else 0

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.rope is not None:
            cos, sin = self.rope(seq_len=seq_len, offset=offset)
            q, k = apply_rope(q, k, cos, sin)

        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)

        present_kv = (k, v) if use_cache else None

        k_exp = self._repeat_kv(k)
        v_exp = self._repeat_kv(v)
        total_len = k_exp.size(2)
        drop_p = self.attn_dropout_p if self.training else 0.0

        if self.use_sdpa and hasattr(F, "scaled_dot_product_attention"):
            if past_kv is None:
                y = F.scaled_dot_product_attention(
                    q, k_exp, v_exp, dropout_p=drop_p, is_causal=True
                )
            elif seq_len == 1:
                y = F.scaled_dot_product_attention(
                    q, k_exp, v_exp, dropout_p=drop_p, is_causal=False
                )
            else:
                q_pos = torch.arange(offset, offset + seq_len, device=x.device).unsqueeze(1)
                k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
                allowed = k_pos <= q_pos
                y = F.scaled_dot_product_attention(
                    q, k_exp, v_exp, attn_mask=allowed, dropout_p=drop_p
                )
        else:
            scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)
            q_pos = torch.arange(offset, offset + seq_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
            allowed = k_pos <= q_pos
            scores = scores.masked_fill(~allowed.unsqueeze(0).unsqueeze(0), float("-inf"))
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            probs = self.attn_dropout(probs)
            y = torch.matmul(probs, v_exp)

        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        out = self.resid_dropout(self.o_proj(y))
        return out, present_kv

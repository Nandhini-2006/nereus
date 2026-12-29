"""Pre-Norm decoder Transformer block with residual connections."""

from __future__ import annotations

import torch
import torch.nn as nn

from neuromind.model.attention import CausalSelfAttention
from neuromind.model.config import NeuroMindConfig
from neuromind.model.ffn import build_ffn
from neuromind.model.norms import build_norm


class TransformerBlock(nn.Module):
    """Single decoder layer: x -> x + Attn(Norm(x)) -> x + FFN(Norm(x))."""

    def __init__(self, config: NeuroMindConfig) -> None:
        super().__init__()
        self.norm1 = build_norm(config.norm_type, config.d_model, config.norm_eps, config.bias)
        self.attn = CausalSelfAttention(config)
        self.norm2 = build_norm(config.norm_type, config.d_model, config.norm_eps, config.bias)
        self.ffn = build_ffn(config)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_out, present_kv = self.attn(self.norm1(x), past_kv=past_kv, use_cache=use_cache)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, present_kv

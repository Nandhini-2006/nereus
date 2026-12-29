"""Position-wise Feed-Forward Networks: GELU MLP and SwiGLU FFN."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuromind.model.config import NeuroMindConfig


class GeluMLP(nn.Module):
    """Standard 2-layer Transformer MLP with GELU activation."""

    def __init__(self, config: NeuroMindConfig) -> None:
        super().__init__()
        self.fc_in = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.fc_out = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc_out(F.gelu(self.fc_in(x), approximate="tanh")))


class SwiGLUFFN(nn.Module):
    """Gated linear unit feed-forward network with SiLU gate (Shazeer, 2020)."""

    def __init__(self, config: NeuroMindConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(gated))


def build_ffn(config: NeuroMindConfig) -> nn.Module:
    if config.ffn_type == "gelu":
        return GeluMLP(config)
    if config.ffn_type == "swiglu":
        return SwiGLUFFN(config)
    raise ValueError(f"Unknown ffn_type: {config.ffn_type}")

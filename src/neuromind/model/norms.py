"""Normalization layers implemented from scratch: RMSNorm and LayerNorm."""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        rms = x_f32.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        out = x_f32 * rms * self.weight.float()
        return out.to(orig_dtype)


class LayerNorm(nn.Module):
    """Standard Layer Normalization with optional bias."""

    def __init__(self, dim: int, eps: float = 1e-5, bias: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        mean = x_f32.mean(dim=-1, keepdim=True)
        var = x_f32.var(dim=-1, keepdim=True, unbiased=False)
        normed = (x_f32 - mean) * torch.rsqrt(var + self.eps)
        out = normed * self.weight.float()
        if self.bias is not None:
            out = out + self.bias.float()
        return out.to(orig_dtype)


def build_norm(norm_type: str, dim: int, eps: float = 1e-5, bias: bool = False) -> nn.Module:
    if norm_type == "rmsnorm":
        return RMSNorm(dim, eps=eps)
    if norm_type == "layernorm":
        return LayerNorm(dim, eps=eps, bias=bias)
    raise ValueError(f"Unknown norm_type: {norm_type}")

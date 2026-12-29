"""AdamW optimizer builder separating weight-decay and no-decay parameter groups."""

from __future__ import annotations

import torch
import torch.nn as nn


def build_adamw(
    model: nn.Module,
    learning_rate: float = 5e-4,
    weight_decay: float = 0.1,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    device: str = "cpu",
) -> torch.optim.AdamW:
    """Apply weight decay only to 2D+ weight tensors, skipping norms and biases."""
    decay_params: list[torch.nn.Parameter] = []
    nodecay_params: list[torch.nn.Parameter] = []
    seen: set[int] = set()

    for _, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    use_fused = device.startswith("cuda") and torch.cuda.is_available()
    kwargs = {"lr": learning_rate, "betas": (beta1, beta2), "eps": eps}
    if use_fused:
        try:
            return torch.optim.AdamW(groups, fused=True, **kwargs)
        except Exception:
            pass
    return torch.optim.AdamW(groups, **kwargs)

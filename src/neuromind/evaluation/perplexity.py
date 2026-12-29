"""Perplexity computation for custom NeuroMindLM and pretrained HF causal LMs."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from neuromind.model.transformer import NeuroMindLM


@torch.no_grad()
def compute_dataset_perplexity(
    model: NeuroMindLM,
    loader: DataLoader,
    device: str = "cpu",
    max_batches: int = 50,
) -> dict[str, float]:
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    for idx, (x, y) in enumerate(loader):
        if idx >= max_batches:
            break
        x = x.to(device)
        y = y.to(device)
        out = model(x, labels=y)
        n_tok = int(y.numel())
        total_nll += float(out["loss"].item()) * n_tok
        total_tokens += n_tok
    if total_tokens == 0:
        return {"loss": float("nan"), "perplexity": float("nan"), "tokens": 0}
    mean_nll = total_nll / total_tokens
    return {
        "loss": round(mean_nll, 5),
        "perplexity": round(math.exp(min(mean_nll, 20.0)), 3),
        "tokens": total_tokens,
    }


@torch.no_grad()
def compute_sliding_perplexity(
    model: Any,
    token_ids: list[int],
    max_length: int = 512,
    stride: int = 256,
    device: str = "cpu",
    is_hf_model: bool = False,
) -> dict[str, float]:
    """Compute exact sliding-window perplexity over a sequence of token IDs."""
    if len(token_ids) < 2:
        return {"loss": float("nan"), "perplexity": float("nan"), "tokens": 0}
    model.eval()
    ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    seq_len = ids.size(1)
    nlls: list[torch.Tensor] = []
    counted = 0
    prev_end = 0

    for begin in range(0, seq_len, stride):
        end = min(begin + max_length, seq_len)
        trg_len = end - prev_end
        chunk = ids[:, begin:end]
        labels = chunk.clone()
        labels[:, :-trg_len] = -100

        if is_hf_model:
            out = model(chunk, labels=labels)
            logits = out.logits
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            valid = shift_labels != -100
            if valid.any():
                nll = F.cross_entropy(
                    shift_logits[valid], shift_labels[valid], reduction="sum"
                )
                nlls.append(nll)
                counted += int(valid.sum().item())
        else:
            out = model(chunk)
            logits = out["logits"]
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            valid = shift_labels != -100
            if valid.any():
                nll = F.cross_entropy(
                    shift_logits[valid], shift_labels[valid], reduction="sum"
                )
                nlls.append(nll)
                counted += int(valid.sum().item())

        prev_end = end
        if end == seq_len:
            break

    if counted == 0 or not nlls:
        return {"loss": float("nan"), "perplexity": float("nan"), "tokens": 0}
    mean_nll = float(torch.stack(nlls).sum().item()) / counted
    return {
        "loss": round(mean_nll, 5),
        "perplexity": round(math.exp(min(mean_nll, 20.0)), 3),
        "tokens": counted,
    }

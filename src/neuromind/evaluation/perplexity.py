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


def compute_bits_per_byte(mean_loss_nats: float, num_tokens: int, num_bytes: int) -> float:
    """Convert cross-entropy loss (nats/token) into tokenizer-agnostic bits per byte (BPB).

    Use BPB (not raw perplexity) when comparing models with different vocabularies
    such as NeuroMind (8k BPE), GPT-2 (50k BPE), and BioGPT (42k BPE).
    """
    if not math.isfinite(mean_loss_nats) or num_bytes <= 0 or num_tokens <= 0:
        return float("nan")
    total_bits = (mean_loss_nats * num_tokens) / math.log(2.0)
    return round(total_bits / num_bytes, 5)


@torch.no_grad()
def compute_sliding_perplexity(
    model: Any,
    token_ids: list[int],
    max_length: int = 512,
    stride: int = 256,
    device: str = "cpu",
    is_hf_model: bool = False,
    total_utf8_bytes: int | None = None,
) -> dict[str, float]:
    """Compute exact sliding-window perplexity (and optional bits-per-byte) over token IDs."""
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
    out = {
        "loss": round(mean_nll, 5),
        "perplexity": round(math.exp(min(mean_nll, 20.0)), 3),
        "tokens": counted,
    }
    if total_utf8_bytes is not None and total_utf8_bytes > 0:
        out["bits_per_byte"] = compute_bits_per_byte(mean_nll, counted, total_utf8_bytes)
    return out

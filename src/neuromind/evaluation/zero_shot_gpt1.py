"""Zero-shot heuristic behaviors from Radford et al. (2018) Section 5 & Figure 2(right).

Evaluates a purely pre-trained causal LM WITHOUT any supervised fine-tuning:
1. Average token log-probability ranking (RACE-style multiple-choice QA & CoLA acceptability)
2. Restricted-vocabulary verbalizer probing (SST-2-style polarity classification)
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from neuromind.model.transformer import NeuroMindLM
from neuromind.tokenizer.wrapper import NeuroTokenizer


@torch.no_grad()
def mean_continuation_logprob(
    model: NeuroMindLM,
    tokenizer: NeuroTokenizer,
    context: str,
    continuation: str,
    device: str = "cpu",
) -> float:
    """Compute average per-token log P(continuation | context)."""
    model.eval()
    ctx_ids = tokenizer.encode(context, add_bos=True) if context else [tokenizer.bos_id]
    cont_ids = tokenizer.encode(continuation)
    if not cont_ids:
        return float("-inf")

    max_len = model.config.max_seq_len
    if len(ctx_ids) + len(cont_ids) > max_len:
        keep_ctx = max(1, max_len - len(cont_ids))
        ctx_ids = ctx_ids[-keep_ctx:]
        cont_ids = cont_ids[: max_len - len(ctx_ids)]

    full = torch.tensor([ctx_ids + cont_ids], dtype=torch.long, device=device)
    logits = model(full)["logits"].float()
    log_probs = F.log_softmax(logits[0], dim=-1)

    start_pos = len(ctx_ids)
    total = 0.0
    for offset, tok_id in enumerate(cont_ids):
        # logits at position (start_pos + offset - 1) predict token at (start_pos + offset)
        total += float(log_probs[start_pos + offset - 1, tok_id].item())
    return total / len(cont_ids)


@torch.no_grad()
def zero_shot_multiple_choice(
    model: NeuroMindLM,
    tokenizer: NeuroTokenizer,
    items: list[dict[str, Any]],
    device: str = "cpu",
) -> dict[str, Any]:
    """Select the candidate answer with the highest average conditional token log-probability."""
    correct = 0
    details: list[dict[str, Any]] = []
    for item in items:
        context = f"{item.get('context', '')} {item['question']}".strip()
        choices: list[str] = list(item["choices"])
        scores = [
            mean_continuation_logprob(model, tokenizer, context, ch, device=device)
            for ch in choices
        ]
        pred = int(max(range(len(scores)), key=lambda i: scores[i]))
        gold = int(item["answer_index"])
        correct += int(pred == gold)
        details.append({"pred": pred, "gold": gold, "scores": [round(s, 4) for s in scores]})

    return {
        "probe": "zero_shot_multiple_choice",
        "num_items": len(items),
        "accuracy": round(correct / max(1, len(items)), 4),
        "details": details,
    }


@torch.no_grad()
def zero_shot_acceptability(
    model: NeuroMindLM,
    tokenizer: NeuroTokenizer,
    pairs: list[tuple[str, str]],
    device: str = "cpu",
) -> dict[str, Any]:
    """CoLA-style ranking probe: valid neurological sentence vs corrupted/implausible variant."""
    correct = 0
    for good_text, bad_text in pairs:
        s_good = mean_continuation_logprob(model, tokenizer, "", good_text, device=device)
        s_bad = mean_continuation_logprob(model, tokenizer, "", bad_text, device=device)
        correct += int(s_good > s_bad)
    return {
        "probe": "zero_shot_acceptability",
        "num_pairs": len(pairs),
        "accuracy": round(correct / max(1, len(pairs)), 4),
    }


@torch.no_grad()
def zero_shot_verbalizer_probe(
    model: NeuroMindLM,
    tokenizer: NeuroTokenizer,
    prompt: str,
    positive_label: str,
    negative_label: str,
    device: str = "cpu",
) -> dict[str, Any]:
    """SST-2-style restricted next-token probability probe over two target concepts."""
    pos_score = mean_continuation_logprob(model, tokenizer, prompt, " " + positive_label, device=device)
    neg_score = mean_continuation_logprob(model, tokenizer, prompt, " " + negative_label, device=device)
    probs = F.softmax(torch.tensor([pos_score, neg_score], dtype=torch.float32), dim=0)
    return {
        "prompt": prompt,
        "positive_label": positive_label,
        "negative_label": negative_label,
        "p_positive": round(float(probs[0].item()), 4),
        "p_negative": round(float(probs[1].item()), 4),
        "predicted": positive_label if pos_score >= neg_score else negative_label,
    }

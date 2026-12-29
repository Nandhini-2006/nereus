"""Autoregressive decoding: greedy, temperature, top-k, top-p, repetition penalty, KV cache."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from neuromind.model.transformer import NeuroMindLM


@torch.no_grad()
def generate_tokens(
    model: NeuroMindLM,
    input_ids: torch.Tensor,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    eos_token_id: int | None = None,
    use_cache: bool = True,
) -> torch.Tensor:
    """Generate token IDs autoregressively from a batch of prompt IDs `(B, T)`."""
    was_training = model.training
    model.eval()
    device = input_ids.device
    max_ctx = model.config.max_seq_len

    generated = input_ids.clone()
    past_kv = None

    for step in range(max_new_tokens):
        if generated.size(1) >= max_ctx:
            # Slide context window cleanly when cache would overflow max_seq_len
            cond = generated[:, -max_ctx:]
            past_kv = None
            out = model(cond, use_cache=use_cache)
            logits = out["logits"][:, -1, :]
            past_kv = out["past_key_values"]
        elif step == 0 or not use_cache or past_kv is None:
            cond = generated[:, -max_ctx:]
            out = model(cond, use_cache=use_cache)
            logits = out["logits"][:, -1, :]
            past_kv = out["past_key_values"]
        else:
            out = model(generated[:, -1:], past_key_values=past_kv, use_cache=True)
            logits = out["logits"][:, -1, :]
            past_kv = out["past_key_values"]

        logits = logits.float()

        # Repetition penalty (Keskar et al., 2019)
        if repetition_penalty != 1.0:
            for b in range(generated.size(0)):
                seen = torch.unique(generated[b])
                vals = logits[b, seen]
                logits[b, seen] = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)

        if temperature <= 0.0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k is not None and top_k > 0:
                k = min(top_k, logits.size(-1))
                threshold = torch.topk(logits, k).values[:, -1, None]
                logits = logits.masked_fill(logits < threshold, float("-inf"))
            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                probs = F.softmax(sorted_logits, dim=-1)
                cumprobs = torch.cumsum(probs, dim=-1)
                remove = cumprobs > top_p
                remove[:, 1:] = remove[:, :-1].clone()
                remove[:, 0] = False
                sorted_logits[remove] = float("-inf")
                logits = torch.zeros_like(logits).scatter(1, sorted_indices, sorted_logits)
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        generated = torch.cat((generated, next_token), dim=1)

        if eos_token_id is not None and torch.all(next_token.squeeze(-1) == eos_token_id):
            break

    if was_training:
        model.train()
    return generated.to(device)


def generate_text(
    model: NeuroMindLM,
    tokenizer,
    prompt: str,
    device: str = "cpu",
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
) -> tuple[str, int]:
    """Encode prompt, generate continuation, and return `(generated_text, num_new_tokens)`."""
    ids = tokenizer.encode(prompt, add_bos=True)
    max_prompt = max(1, model.config.max_seq_len - 1)
    if len(ids) > max_prompt:
        ids = ids[-max_prompt:]
    prompt_tensor = torch.tensor([ids], dtype=torch.long, device=device)
    out = generate_tokens(
        model=model,
        input_ids=prompt_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        eos_token_id=tokenizer.eos_id,
    )
    new_ids = out[0, len(ids) :].tolist()
    if tokenizer.eos_id in new_ids:
        new_ids = new_ids[: new_ids.index(tokenizer.eos_id)]
    text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    return text, len(new_ids)

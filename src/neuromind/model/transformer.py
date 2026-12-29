"""Full NeuroMind decoder-only Transformer for causal language modeling."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from neuromind.model.block import TransformerBlock
from neuromind.model.config import NeuroMindConfig
from neuromind.model.embeddings import LearnedPositionalEmbedding
from neuromind.model.norms import build_norm


class NeuroMindLM(nn.Module):
    """GPT-style decoder-only Transformer built from scratch in PyTorch."""

    def __init__(self, config: NeuroMindConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = config.gradient_checkpointing

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        if config.pos_encoding == "learned":
            self.pos_emb: LearnedPositionalEmbedding | None = LearnedPositionalEmbedding(
                config.max_seq_len, config.d_model
            )
        else:
            self.pos_emb = None

        self.emb_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = build_norm(config.norm_type, config.d_model, config.norm_eps, config.bias)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2*L) as in GPT-2
        resid_scale = 1.0 / math.sqrt(2.0 * max(1, config.n_layers))
        for name, param in self.named_parameters():
            if name.endswith(("o_proj.weight", "fc_out.weight", "down_proj.weight")):
                nn.init.normal_(param, mean=0.0, std=config.initializer_range * resid_scale)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def count_parameters(self, trainable_only: bool = False) -> int:
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if trainable_only and not p.requires_grad:
                continue
            if id(p) in seen:
                continue
            seen.add(id(p))
            total += p.numel()
        return total

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        """Return final normalized hidden states `h_l` shaped `(B, T, d_model)`."""
        _, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len and not use_cache:
            raise ValueError(
                f"Input length {seq_len} exceeds model max_seq_len={self.config.max_seq_len}"
            )

        offset = past_key_values[0][0].size(2) if past_key_values is not None else 0
        x = self.token_emb(input_ids)
        if self.pos_emb is not None:
            x = x + self.pos_emb(seq_len=seq_len, offset=offset, device=input_ids.device).unsqueeze(0)
        x = self.emb_dropout(x)

        new_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, block in enumerate(self.blocks):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            if self.gradient_checkpointing and self.training and not use_cache:
                x, _ = checkpoint(
                    lambda h, blk=block: blk(h, past_kv=None, use_cache=False),
                    x,
                    use_reentrant=False,
                )
            else:
                x, present = block(x, past_kv=layer_past, use_cache=use_cache)
                if use_cache and present is not None:
                    new_kv.append(present)

        x = self.final_norm(x)
        return x, (new_kv if use_cache else None)

    def load_partial_pretrained(
        self,
        state_dict: dict[str, torch.Tensor],
        num_layers_to_transfer: int | None = None,
    ) -> dict[str, int]:
        """Transfer embeddings and the first `k` Transformer blocks (GPT-1 Fig. 2 left ablation).

        Always transfers `token_emb`, `pos_emb` (if present), and `final_norm` when `k > 0`.
        Blocks with index `>= k` remain freshly initialized.
        """
        k = self.config.n_layers if num_layers_to_transfer is None else max(0, min(num_layers_to_transfer, self.config.n_layers))
        current = self.state_dict()
        loaded = 0
        skipped = 0

        for key, tensor in state_dict.items():
            if key not in current or current[key].shape != tensor.shape:
                skipped += 1
                continue
            if key.startswith("blocks."):
                try:
                    blk_idx = int(key.split(".")[1])
                except ValueError:
                    skipped += 1
                    continue
                if blk_idx >= k:
                    skipped += 1
                    continue
            current[key].copy_(tensor)
            loaded += 1

        return {"layers_transferred": k, "tensors_loaded": loaded, "tensors_skipped": skipped}

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        ignore_index: int = -100,
    ) -> dict[str, torch.Tensor | list[tuple[torch.Tensor, torch.Tensor]] | None]:
        x, new_kv = self.forward_hidden(
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.lm_head(x)

        loss: torch.Tensor | None = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                labels.reshape(-1),
                ignore_index=ignore_index,
            )

        return {
            "logits": logits,
            "loss": loss,
            "past_key_values": new_kv if use_cache else None,
        }

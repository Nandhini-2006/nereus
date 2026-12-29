"""GPT-1 (Radford et al., 2018) traversal-style input transformations and task heads.

Implements:
- Section 3.2: Discriminative fine-tuning head `P(y|x) = softmax(h_l^m W_y)` and
  joint objective `L_3(C) = L_2(C) + lambda * L_1(C)` (Eq. 3-5).
- Section 3.3 & Figure 1(right): Traversal-style input transformations for:
  1. Single-sequence Classification (`[<s>, text, <e>]`)
  2. Entailment / Claim Verification (`[<s>, premise, <$>, hypothesis, <e>]`)
  3. Dual-order Similarity (`[<s>, t1, <$>, t2, <e>]` + `[<s>, t2, <$>, t1, <e>]`)
  4. Multiple-Choice QA (`[<s>, context, question, <$>, answer_k, <e>]`)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuromind.constants import SEP_TOKEN
from neuromind.model.transformer import NeuroMindLM
from neuromind.tokenizer.wrapper import NeuroTokenizer


class GPT1InputTransformer:
    """Formats structured neurological inputs into contiguous GPT-1 token sequences."""

    def __init__(self, tokenizer: NeuroTokenizer, max_seq_len: int) -> None:
        self.tok = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.start_id = tokenizer.bos_id
        self.extract_id = tokenizer.eos_id
        self.delim_id = tokenizer._tok.token_to_id(SEP_TOKEN)
        if self.delim_id is None:
            self.delim_id = tokenizer.eos_id

    def _fit_segments(self, segments: list[list[int]]) -> tuple[list[int], int]:
        """Pack `[<s>, seg0, <$>, seg1, ..., <e>]` cleanly inside `max_seq_len`."""
        overhead = 2 + max(0, len(segments) - 1)
        budget = max(1, self.max_seq_len - overhead)
        total_len = sum(len(s) for s in segments)

        if total_len > budget:
            # Allocate proportionally, prioritizing shorter trailing segments (hypothesis / choice)
            trimmed: list[list[int]] = []
            remaining = budget
            for i, seg in enumerate(reversed(segments)):
                share = max(1, remaining // (len(segments) - i))
                piece = seg[:share] if i > 0 else seg[: max(1, min(len(seg), budget // 2))]
                trimmed.append(piece)
                remaining = max(0, remaining - len(piece))
            segments = list(reversed(trimmed))

        seq: list[int] = [self.start_id]
        for idx, seg in enumerate(segments):
            if idx > 0:
                seq.append(self.delim_id)
            seq.extend(seg)
        seq.append(self.extract_id)
        extract_pos = len(seq) - 1
        return seq, extract_pos

    def encode_classification(self, text: str) -> tuple[list[int], int]:
        return self._fit_segments([self.tok.encode(text)])

    def encode_entailment(self, premise: str, hypothesis: str) -> tuple[list[int], int]:
        return self._fit_segments([self.tok.encode(premise), self.tok.encode(hypothesis)])

    def encode_similarity_pair(
        self,
        text_a: str,
        text_b: str,
    ) -> tuple[tuple[list[int], int], tuple[list[int], int]]:
        ids_a = self.tok.encode(text_a)
        ids_b = self.tok.encode(text_b)
        fwd = self._fit_segments([ids_a, ids_b])
        rev = self._fit_segments([ids_b, ids_a])
        return fwd, rev

    def encode_multiple_choice(
        self,
        context: str,
        question: str,
        choices: list[str],
    ) -> list[tuple[list[int], int]]:
        ctx_q = self.tok.encode(f"{context.strip()} {question.strip()}".strip())
        return [self._fit_segments([ctx_q, self.tok.encode(choice)]) for choice in choices]

    def pad_batch(
        self,
        items: list[tuple[list[int], int]],
        device: str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(input_ids, extract_positions, lm_labels)` padded cleanly."""
        max_len = max(len(seq) for seq, _ in items)
        bsz = len(items)
        input_ids = torch.full((bsz, max_len), self.tok.pad_id, dtype=torch.long, device=device)
        lm_labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)
        extract_pos = torch.zeros(bsz, dtype=torch.long, device=device)

        for i, (seq, pos) in enumerate(items):
            t = len(seq)
            ten = torch.tensor(seq, dtype=torch.long, device=device)
            input_ids[i, :t] = ten
            if t > 1:
                lm_labels[i, : t - 1] = ten[1:]
            extract_pos[i] = pos
        return input_ids, extract_pos, lm_labels


class NeuroMindForSequenceTask(nn.Module):
    """GPT-1 fine-tuning wrapper over NeuroMindLM with Eq. 5 auxiliary LM loss.

    Adds only a single linear layer `W_y` on top of the final hidden representation
    `h_l^m` extracted at the delimiter/end token `<e>`.
    """

    def __init__(
        self,
        backbone: NeuroMindLM,
        num_labels: int,
        task_type: str = "classification",   # classification | entailment | similarity | multiple_choice
        classifier_dropout: float = 0.1,
        aux_lm_lambda: float = 0.5,
    ) -> None:
        super().__init__()
        if task_type not in ("classification", "entailment", "similarity", "multiple_choice"):
            raise ValueError(f"Unsupported GPT-1 task_type: {task_type}")
        self.backbone = backbone
        self.task_type = task_type
        self.num_labels = int(num_labels)
        self.aux_lm_lambda = float(aux_lm_lambda)

        self.cls_dropout = nn.Dropout(classifier_dropout)
        out_dim = 1 if task_type == "multiple_choice" else self.num_labels
        self.task_head = nn.Linear(backbone.config.d_model, out_dim)
        nn.init.normal_(self.task_head.weight, mean=0.0, std=backbone.config.initializer_range)
        nn.init.zeros_(self.task_head.bias)

    def _extract_repr(
        self,
        input_ids: torch.Tensor,
        extract_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden, _ = self.backbone.forward_hidden(input_ids)
        bsz = hidden.size(0)
        batch_idx = torch.arange(bsz, device=hidden.device)
        pooled = hidden[batch_idx, extract_pos, :]  # h_l^m: (B, d_model)
        return hidden, pooled

    def _aux_lm_loss(self, hidden: torch.Tensor, lm_labels: torch.Tensor | None) -> torch.Tensor | None:
        if lm_labels is None or self.aux_lm_lambda <= 0.0:
            return None
        logits = self.backbone.lm_head(hidden)
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            lm_labels.reshape(-1),
            ignore_index=-100,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        extract_pos: torch.Tensor,
        labels: torch.Tensor | None = None,
        lm_labels: torch.Tensor | None = None,
        # Optional second ordering tensors for GPT-1 symmetric Similarity task
        input_ids_rev: torch.Tensor | None = None,
        extract_pos_rev: torch.Tensor | None = None,
        lm_labels_rev: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        if self.task_type == "similarity":
            if input_ids_rev is None or extract_pos_rev is None:
                raise ValueError("similarity task requires both forward and reversed input pairs")
            h_fwd, p_fwd = self._extract_repr(input_ids, extract_pos)
            h_rev, p_rev = self._extract_repr(input_ids_rev, extract_pos_rev)
            # Paper Fig. 1 (Similarity): element-wise sum of both order representations
            logits = self.task_head(self.cls_dropout(p_fwd + p_rev))
            lm_l1 = self._aux_lm_loss(h_fwd, lm_labels)
            lm_l2 = self._aux_lm_loss(h_rev, lm_labels_rev)
            aux_loss = (
                0.5 * (lm_l1 + lm_l2) if (lm_l1 is not None and lm_l2 is not None) else (lm_l1 or lm_l2)
            )
        elif self.task_type == "multiple_choice":
            # input_ids shape: (B, K, T), extract_pos: (B, K)
            bsz, num_choices, seq_len = input_ids.shape
            flat_ids = input_ids.reshape(bsz * num_choices, seq_len)
            flat_pos = extract_pos.reshape(bsz * num_choices)
            hidden, pooled = self._extract_repr(flat_ids, flat_pos)
            choice_scores = self.task_head(self.cls_dropout(pooled)).view(bsz, num_choices)
            logits = choice_scores
            flat_lm = lm_labels.reshape(bsz * num_choices, seq_len) if lm_labels is not None else None
            aux_loss = self._aux_lm_loss(hidden, flat_lm)
        else:
            hidden, pooled = self._extract_repr(input_ids, extract_pos)
            logits = self.task_head(self.cls_dropout(pooled))
            aux_loss = self._aux_lm_loss(hidden, lm_labels)

        task_loss: torch.Tensor | None = None
        total_loss: torch.Tensor | None = None
        if labels is not None:
            task_loss = F.cross_entropy(logits.float(), labels.long())
            if aux_loss is not None:
                total_loss = task_loss + self.aux_lm_lambda * aux_loss  # Eq. 5
            else:
                total_loss = task_loss

        return {
            "logits": logits,
            "task_loss": task_loss,
            "aux_lm_loss": aux_loss,
            "loss": total_loss,
        }

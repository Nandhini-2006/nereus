"""Stage 2 GPT-1 discriminative fine-tuning loop & neurological task dataset builders."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from neuromind.constants import CORE_DISEASES, EVIDENCE_TIERS
from neuromind.model.config import NeuroMindConfig
from neuromind.model.task_heads import GPT1InputTransformer, NeuroMindForSequenceTask
from neuromind.model.transformer import NeuroMindLM
from neuromind.schemas import DocumentRecord
from neuromind.tokenizer.wrapper import NeuroTokenizer
from neuromind.training.optimizer import build_adamw
from neuromind.utils.checkpoints import CheckpointManager
from neuromind.utils.hardware import resolve_device_and_precision
from neuromind.utils.io_utils import read_jsonl, write_json
from neuromind.utils.logging_utils import JsonlMetricsLogger, get_logger
from neuromind.utils.reproducibility import set_seed

logger = get_logger("neuromind.training.gpt1_finetuner")


@dataclass
class TaskExample:
    text_a: str
    label: int
    text_b: str = ""
    choices: list[str] | None = None


def build_disease_classification_examples(docs: list[DocumentRecord]) -> tuple[list[TaskExample], list[str]]:
    """Build Stage 2 single-label neurological disease classification examples."""
    label_names = list(CORE_DISEASES)
    l2i = {name: i for i, name in enumerate(label_names)}
    examples: list[TaskExample] = []
    for d in docs:
        primary = next((dis for dis in d.diseases if dis in l2i), None)
        if primary is None:
            continue
        examples.append(TaskExample(text_a=f"{d.title}. {d.text}", label=l2i[primary]))
    return examples, label_names


def build_evidence_tier_examples(docs: list[DocumentRecord]) -> tuple[list[TaskExample], list[str]]:
    """Build Stage 2 evidence-tier classification (established vs emerging/preclinical)."""
    label_names = list(EVIDENCE_TIERS)
    l2i = {name: i for i, name in enumerate(label_names)}
    examples: list[TaskExample] = []
    for d in docs:
        tier = d.evidence_level if d.evidence_level in l2i else "uncertain"
        examples.append(TaskExample(text_a=f"{d.title}. {d.text}", label=l2i[tier]))
    return examples, label_names


def build_entailment_examples(docs: list[DocumentRecord], seed: int = 42) -> tuple[list[TaskExample], list[str]]:
    """Build neurological claim-verification NLI examples (entailed vs contradicted)."""
    rng = random.Random(seed)
    label_names = ["entailed", "contradicted"]
    examples: list[TaskExample] = []
    if len(docs) < 2:
        return examples, label_names

    for i, doc in enumerate(docs):
        sents = [s.strip() for s in doc.text.split(". ") if len(s.split()) >= 6]
        if not sents:
            continue
        # Positive (entailed): premise + claim drawn from the same document
        claim_pos = sents[0] if sents[0].endswith(".") else sents[0] + "."
        premise = ". ".join(sents[1:]) if len(sents) > 1 else doc.text
        examples.append(TaskExample(text_a=premise, text_b=claim_pos, label=0))

        # Negative (contradicted/mismatched): premise from doc i + claim from a different disease doc
        others = [d for j, d in enumerate(docs) if j != i and d.diseases != doc.diseases] or [
            d for j, d in enumerate(docs) if j != i
        ]
        other = rng.choice(others)
        other_sents = [s.strip() for s in other.text.split(". ") if len(s.split()) >= 6]
        if other_sents:
            claim_neg = other_sents[0] if other_sents[0].endswith(".") else other_sents[0] + "."
            examples.append(TaskExample(text_a=premise, text_b=claim_neg, label=1))

    rng.shuffle(examples)
    return examples, label_names


def build_similarity_examples(docs: list[DocumentRecord], seed: int = 42) -> tuple[list[TaskExample], list[str]]:
    """Build dual-order clinical document similarity pairs (same disease vs different)."""
    rng = random.Random(seed)
    label_names = ["different_topic", "same_disease"]
    examples: list[TaskExample] = []
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            same = bool(set(docs[i].diseases) & set(docs[j].diseases))
            examples.append(
                TaskExample(
                    text_a=f"{docs[i].title}. {docs[i].text[:350]}",
                    text_b=f"{docs[j].title}. {docs[j].text[:350]}",
                    label=1 if same else 0,
                )
            )
    rng.shuffle(examples)
    return examples, label_names


def build_multiple_choice_examples(docs: list[DocumentRecord], seed: int = 42) -> tuple[list[TaskExample], list[str]]:
    """Build 4-choice neurological disease identification QA examples from corpus abstracts."""
    rng = random.Random(seed)
    all_diseases = list(CORE_DISEASES)
    examples: list[TaskExample] = []
    for d in docs:
        primary = next((dis for dis in d.diseases if dis in all_diseases), None)
        if primary is None:
            continue
        distractors = [dis for dis in all_diseases if dis != primary]
        picked = rng.sample(distractors, k=min(3, len(distractors)))
        options = [primary, *picked]
        rng.shuffle(options)
        gold_idx = options.index(primary)
        pretty = [opt.replace("_", " ").title() for opt in options]
        # Mask disease name cues lightly from the question string
        examples.append(
            TaskExample(
                text_a=d.text[:350],
                text_b="Which neurological disorder is described by this passage?",
                choices=pretty,
                label=gold_idx,
            )
        )
    return examples, [f"choice_{i}" for i in range(4)]


def build_task_examples(
    docs: list[DocumentRecord],
    task_name: str,
    seed: int = 42,
) -> tuple[list[TaskExample], list[str], str]:
    """Return `(examples, label_names, model_task_type)`."""
    if task_name == "classification":
        ex, names = build_disease_classification_examples(docs)
        return ex, names, "classification"
    if task_name == "evidence":
        ex, names = build_evidence_tier_examples(docs)
        return ex, names, "classification"
    if task_name == "entailment":
        ex, names = build_entailment_examples(docs, seed=seed)
        return ex, names, "entailment"
    if task_name == "similarity":
        ex, names = build_similarity_examples(docs, seed=seed)
        return ex, names, "similarity"
    if task_name == "multiple_choice":
        ex, names = build_multiple_choice_examples(docs, seed=seed)
        return ex, names, "multiple_choice"
    raise ValueError(f"Unknown GPT-1 task: {task_name}")


def _linear_warmup_decay_lr(step: int, total_steps: int, max_lr: float, warmup_ratio: float) -> float:
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return max(0.0, max_lr * (1.0 - progress))


class GPT1FineTuner:
    """Executes Stage 2 discriminative fine-tuning following Radford et al. (2018)."""

    def __init__(
        self,
        cfg: dict[str, Any],
        model_cfg: NeuroMindConfig | None = None,
    ) -> None:
        self.cfg = cfg
        self.device, self.precision = resolve_device_and_precision(
            str(cfg.get("device", "auto")),
            str(cfg.get("precision", "auto")),
        )
        set_seed(int(cfg.get("seed", 42)))
        self.tokenizer = NeuroTokenizer.load(cfg["tokenizer_dir"])
        self.model_cfg = model_cfg
        self.input_tx = GPT1InputTransformer(
            self.tokenizer,
            max_seq_len=int(cfg.get("max_seq_len", 128)),
        )

    def _init_backbone(self, pretrained_checkpoint: str | Path | None, layers_to_transfer: int | None) -> NeuroMindLM:
        if pretrained_checkpoint and Path(pretrained_checkpoint).exists():
            payload = CheckpointManager.load(pretrained_checkpoint, device="cpu")
            cfg = NeuroMindConfig.from_dict(payload["model_config"])
            backbone = NeuroMindLM(cfg)
            info = backbone.load_partial_pretrained(
                payload["model_state_dict"],
                num_layers_to_transfer=layers_to_transfer,
            )
            logger.info("Loaded pre-trained weights (partial transfer): %s", info)
            return backbone.to(self.device)

        if self.model_cfg is None:
            raise ValueError("No pretrained checkpoint found and no fallback model_cfg provided.")
        cfg = self.model_cfg
        cfg.vocab_size = self.tokenizer.vocab_size
        logger.info("Initializing randomly (no pre-training ablation): %s", cfg.name)
        return NeuroMindLM(cfg).to(self.device)

    def _run_batch(
        self,
        model: NeuroMindForSequenceTask,
        batch: list[TaskExample],
        task_type: str,
    ) -> dict[str, torch.Tensor | None]:
        labels = torch.tensor([ex.label for ex in batch], dtype=torch.long, device=self.device)
        if task_type == "similarity":
            fwd_items = []
            rev_items = []
            for ex in batch:
                f, r = self.input_tx.encode_similarity_pair(ex.text_a, ex.text_b)
                fwd_items.append(f)
                rev_items.append(r)
            ids_f, pos_f, lm_f = self.input_tx.pad_batch(fwd_items, device=self.device)
            ids_r, pos_r, lm_r = self.input_tx.pad_batch(rev_items, device=self.device)
            return model(
                input_ids=ids_f,
                extract_pos=pos_f,
                labels=labels,
                lm_labels=lm_f,
                input_ids_rev=ids_r,
                extract_pos_rev=pos_r,
                lm_labels_rev=lm_r,
            )

        if task_type == "multiple_choice":
            # Flatten choices then reshape (B, K, T)
            flat_items = []
            num_choices = len(batch[0].choices or [])
            for ex in batch:
                assert ex.choices is not None
                flat_items.extend(
                    self.input_tx.encode_multiple_choice(ex.text_a, ex.text_b, ex.choices)
                )
            flat_ids, flat_pos, flat_lm = self.input_tx.pad_batch(flat_items, device=self.device)
            seq_len = flat_ids.size(1)
            bsz = len(batch)
            return model(
                input_ids=flat_ids.view(bsz, num_choices, seq_len),
                extract_pos=flat_pos.view(bsz, num_choices),
                labels=labels,
                lm_labels=flat_lm.view(bsz, num_choices, seq_len),
            )

        items = [
            self.input_tx.encode_entailment(ex.text_a, ex.text_b)
            if task_type == "entailment"
            else self.input_tx.encode_classification(ex.text_a)
            for ex in batch
        ]
        ids, pos, lm_labels = self.input_tx.pad_batch(items, device=self.device)
        return model(input_ids=ids, extract_pos=pos, labels=labels, lm_labels=lm_labels)

    @torch.no_grad()
    def _eval_accuracy(
        self,
        model: NeuroMindForSequenceTask,
        examples: list[TaskExample],
        task_type: str,
        batch_size: int = 4,
    ) -> tuple[float, float]:
        if not examples:
            return 0.0, float("nan")
        model.eval()
        correct = 0
        total = 0
        loss_sum = 0.0
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            out = self._run_batch(model, batch, task_type)
            preds = out["logits"].argmax(dim=-1)
            labels = torch.tensor([ex.label for ex in batch], dtype=torch.long, device=self.device)
            correct += int((preds == labels).sum().item())
            total += len(batch)
            loss_sum += float(out["task_loss"].item()) * len(batch)
        model.train()
        return correct / max(1, total), loss_sum / max(1, total)

    def train(
        self,
        train_docs: list[DocumentRecord] | None = None,
        val_docs: list[DocumentRecord] | None = None,
        use_pretrained: bool = True,
        layers_to_transfer: int | None = None,
        aux_lm_lambda: float | None = None,
        save_checkpoint: bool = True,
    ) -> dict[str, Any]:
        task_name = str(self.cfg.get("task", "classification"))
        seed = int(self.cfg.get("seed", 42))

        if train_docs is None:
            train_docs = [DocumentRecord.from_dict(r) for r in read_jsonl(self.cfg["train_jsonl"])]
        if val_docs is None and self.cfg.get("val_jsonl") and Path(self.cfg["val_jsonl"]).exists():
            val_docs = [DocumentRecord.from_dict(r) for r in read_jsonl(self.cfg["val_jsonl"])]
        val_docs = val_docs or []

        train_ex, label_names, task_type = build_task_examples(train_docs, task_name, seed=seed)
        val_ex, _, _ = build_task_examples(val_docs, task_name, seed=seed + 1)
        if not train_ex:
            raise ValueError(f"No training examples produced for GPT-1 task '{task_name}'.")

        lam = self.cfg.get("aux_lm_lambda", 0.5) if aux_lm_lambda is None else aux_lm_lambda
        transfer_k = self.cfg.get("layers_to_transfer") if layers_to_transfer is None else layers_to_transfer
        ckpt_path = self.cfg.get("pretrained_checkpoint") if use_pretrained else None

        backbone = self._init_backbone(ckpt_path, layers_to_transfer=transfer_k)
        # Keep sequence lengths strictly within backbone positional capacity
        self.input_tx.max_seq_len = min(self.input_tx.max_seq_len, backbone.config.max_seq_len)

        model = NeuroMindForSequenceTask(
            backbone=backbone,
            num_labels=len(label_names),
            task_type=task_type,
            classifier_dropout=float(self.cfg.get("classifier_dropout", 0.1)),
            aux_lm_lambda=float(lam),
        ).to(self.device)

        epochs = int(self.cfg.get("epochs", 3))
        batch_size = max(1, int(self.cfg.get("batch_size", 4)))
        max_lr = float(self.cfg.get("learning_rate", 6.25e-5))
        warmup_ratio = float(self.cfg.get("warmup_ratio", 0.002))
        max_grad_norm = float(self.cfg.get("max_grad_norm", 1.0))

        optimizer = build_adamw(
            model,
            learning_rate=max_lr,
            weight_decay=float(self.cfg.get("weight_decay", 0.01)),
            device=self.device,
        )
        steps_per_epoch = max(1, (len(train_ex) + batch_size - 1) // batch_size)
        total_steps = steps_per_epoch * epochs

        rng = random.Random(seed)
        global_step = 0
        output_dir = Path(self.cfg.get("output_dir", "checkpoints/gpt1_tasks/run"))
        log_dir = Path(self.cfg.get("log_dir", "artifacts/logs"))
        metrics = JsonlMetricsLogger(log_dir / f"{self.cfg.get('run_name', 'gpt1_task')}.jsonl")

        final_task_loss = 0.0
        final_aux_loss = 0.0
        model.train()

        for epoch in range(1, epochs + 1):
            shuffled = list(train_ex)
            rng.shuffle(shuffled)
            for start in range(0, len(shuffled), batch_size):
                batch = shuffled[start : start + batch_size]
                lr = _linear_warmup_decay_lr(global_step, total_steps, max_lr, warmup_ratio)
                for g in optimizer.param_groups:
                    g["lr"] = lr

                optimizer.zero_grad(set_to_none=True)
                out = self._run_batch(model, batch, task_type)
                loss = out["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

                final_task_loss = float(out["task_loss"].item())
                final_aux_loss = float(out["aux_lm_loss"].item()) if out["aux_lm_loss"] is not None else 0.0
                global_step += 1

            tr_acc, tr_loss = self._eval_accuracy(model, train_ex, task_type, batch_size=batch_size)
            va_acc, va_loss = self._eval_accuracy(model, val_ex, task_type, batch_size=batch_size) if val_ex else (0.0, float("nan"))
            metrics.log(
                {
                    "epoch": epoch,
                    "step": global_step,
                    "task": task_name,
                    "use_pretrained": use_pretrained,
                    "layers_transferred": transfer_k,
                    "aux_lm_lambda": float(lam),
                    "train_acc": round(tr_acc, 4),
                    "train_task_loss": round(tr_loss, 4),
                    "val_acc": round(va_acc, 4),
                    "val_task_loss": None if va_loss != va_loss else round(va_loss, 4),
                }
            )

        train_acc, train_loss = self._eval_accuracy(model, train_ex, task_type, batch_size=batch_size)
        val_acc, val_loss = self._eval_accuracy(model, val_ex, task_type, batch_size=batch_size) if val_ex else (0.0, float("nan"))

        summary = {
            "task": task_name,
            "task_type": task_type,
            "label_names": label_names,
            "use_pretrained": use_pretrained,
            "layers_transferred": backbone.config.n_layers if (use_pretrained and transfer_k is None) else (transfer_k if use_pretrained else 0),
            "aux_lm_lambda": float(lam),
            "train_examples": len(train_ex),
            "val_examples": len(val_ex),
            "epochs": epochs,
            "total_steps": global_step,
            "train_acc": round(train_acc, 4),
            "train_task_loss": round(train_loss, 4),
            "last_aux_lm_loss": round(final_aux_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_task_loss": None if val_loss != val_loss else round(val_loss, 4),
            "device": self.device,
        }

        if save_checkpoint:
            output_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "task_head_state_dict": model.task_head.state_dict(),
                    "backbone_state_dict": model.backbone.state_dict(),
                    "model_config": model.backbone.config.to_dict(),
                    "summary": summary,
                },
                output_dir / "gpt1_task_model.pt",
            )
            write_json(summary, output_dir / "summary.json")

        return summary

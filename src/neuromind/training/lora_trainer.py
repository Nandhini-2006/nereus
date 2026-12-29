"""Parameter-efficient LoRA fine-tuning trainer for pretrained biomedical LMs (BioGPT / GPT-2)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from neuromind.utils.hardware import resolve_device_and_precision
from neuromind.utils.io_utils import read_jsonl, write_json
from neuromind.utils.logging_utils import JsonlMetricsLogger, get_logger
from neuromind.utils.memory import clear_memory, is_oom_error
from neuromind.utils.reproducibility import set_seed

logger = get_logger("neuromind.trainer.lora")


class _TextCausalDataset(Dataset):
    def __init__(self, jsonl_path: str | Path, tokenizer, max_seq_len: int = 256) -> None:
        rows = read_jsonl(jsonl_path)
        self.samples: list[dict[str, torch.Tensor]] = []
        for row in rows:
            title = str(row.get("title", "")).strip()
            text = str(row.get("text", "")).strip()
            if not text:
                continue
            full = f"{title}\n{text}" if title else text
            enc = tokenizer(
                full,
                truncation=True,
                max_length=max_seq_len,
                padding="max_length",
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].squeeze(0)
            attn_mask = enc["attention_mask"].squeeze(0)
            labels = input_ids.clone()
            labels[attn_mask == 0] = -100
            self.samples.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.samples[idx]


class LoRATrainer:
    """Fine-tunes a pretrained Hugging Face causal LM with PEFT LoRA adapters."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.device, self.precision = resolve_device_and_precision(
            str(cfg.get("device", "auto")),
            str(cfg.get("precision", "fp16")),
        )
        set_seed(int(cfg.get("seed", 42)))

    def train(self) -> dict[str, Any]:
        try:
            from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        except ImportError as exc:
            raise ImportError(
                "PEFT is required for LoRA fine-tuning. Install via: pip install peft"
            ) from exc

        from neuromind.model.hf_adapter import DEFAULT_HF_REVISIONS
        from transformers import AutoModelForCausalLM, AutoTokenizer

        base_model_name = str(self.cfg["base_model"])
        model_revision = self.cfg.get("model_revision") or DEFAULT_HF_REVISIONS.get(base_model_name)
        if model_revision is None and not Path(base_model_name).exists():
            raise ValueError(
                f"Unpinned Hugging Face model '{base_model_name}'. "
                "Set `model_revision` to an immutable 40-char commit SHA in your LoRA YAML config."
            )
        output_dir = Path(self.cfg.get("output_dir", "checkpoints/lora/run"))
        output_dir.mkdir(parents=True, exist_ok=True)
        log_dir = Path(self.cfg.get("log_dir", "artifacts/logs"))
        metrics_logger = JsonlMetricsLogger(log_dir / f"{self.cfg.get('run_name', 'lora')}.jsonl")

        tokenizer = AutoTokenizer.from_pretrained(  # nosec B615
            base_model_name,
            revision=model_revision,
            trust_remote_code=False,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        load_kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
        use_4bit = bool(self.cfg.get("load_in_4bit", False)) and self.device.startswith("cuda")
        use_8bit = bool(self.cfg.get("load_in_8bit", False)) and self.device.startswith("cuda")

        if use_4bit or use_8bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=use_4bit,
                load_in_8bit=use_8bit and not use_4bit,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["torch_dtype"] = (
                torch.float16 if (self.device.startswith("cuda") and self.precision == "fp16") else torch.float32
            )

        logger.info("Loading base model %s@%s (device=%s, precision=%s)", base_model_name, model_revision or "local", self.device, self.precision)
        model = AutoModelForCausalLM.from_pretrained(  # nosec B615
            base_model_name,
            revision=model_revision,
            trust_remote_code=False,
            **load_kwargs,
        )
        if not (use_4bit or use_8bit):
            model.to(self.device)
        if use_4bit or use_8bit:
            model = prepare_model_for_kbit_training(model)

        if bool(self.cfg.get("gradient_checkpointing", True)) and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            if hasattr(model.config, "use_cache"):
                model.config.use_cache = False

        lora_cfg_dict = self.cfg.get("lora", {})
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(lora_cfg_dict.get("r", 8)),
            lora_alpha=int(lora_cfg_dict.get("lora_alpha", 16)),
            lora_dropout=float(lora_cfg_dict.get("lora_dropout", 0.05)),
            bias=str(lora_cfg_dict.get("bias", "none")),
            target_modules=list(lora_cfg_dict.get("target_modules", ["q_proj", "v_proj"])),
        )
        model = get_peft_model(model, lora_config)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        logger.info("LoRA trainable params: %d / %d (%.2f%%)", trainable, total, 100.0 * trainable / max(1, total))

        max_seq_len = int(self.cfg.get("max_seq_len", 256))
        train_ds = _TextCausalDataset(self.cfg["train_jsonl"], tokenizer, max_seq_len=max_seq_len)
        val_ds = None
        if self.cfg.get("val_jsonl") and Path(self.cfg["val_jsonl"]).exists():
            val_ds = _TextCausalDataset(self.cfg["val_jsonl"], tokenizer, max_seq_len=max_seq_len)

        train_loader = DataLoader(train_ds, batch_size=int(self.cfg.get("batch_size", 1)), shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=int(self.cfg.get("batch_size", 1)), shuffle=False) if val_ds else None

        grad_accum = max(1, int(self.cfg.get("grad_accum_steps", 8)))
        max_steps = int(self.cfg.get("max_steps", 200))
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=float(self.cfg.get("learning_rate", 2e-4)),
            weight_decay=float(self.cfg.get("weight_decay", 0.01)),
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(self.device.startswith("cuda") and self.precision == "fp16" and not (use_4bit or use_8bit)))

        step = 0
        running = 0.0
        running_n = 0
        model.train()
        try:
            while step < max_steps:
                for batch in train_loader:
                    if step >= max_steps:
                        break
                    batch = {k: v.to(self.device) for k, v in batch.items()}
                    with torch.amp.autocast(
                        device_type="cuda",
                        dtype=torch.float16,
                        enabled=(self.device.startswith("cuda") and self.precision == "fp16"),
                    ):
                        out = model(**batch)
                        loss = out.loss / grad_accum
                    scaler.scale(loss).backward()
                    running += float(loss.item()) * grad_accum
                    running_n += 1

                    if running_n % grad_accum == 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad],
                            float(self.cfg.get("max_grad_norm", 1.0)),
                        )
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        step += 1
                        if step % int(self.cfg.get("log_interval", 10)) == 0 or step == max_steps:
                            avg_l = running / max(1, running_n)
                            logger.info("LoRA step %d/%d | loss=%.4f | ppl=%.2f", step, max_steps, avg_l, math.exp(min(avg_l, 20.0)))
                            metrics_logger.log({"event": "lora_train", "step": step, "loss": round(avg_l, 5)})
                            running = 0.0
                            running_n = 0
        except RuntimeError as exc:
            if is_oom_error(exc):
                clear_memory()
                raise RuntimeError("LoRA OOM on current device. Reduce max_seq_len or enable 4-bit QLoRA.") from exc
            raise

        val_loss = None
        if val_loader is not None and len(val_loader) > 0:
            model.eval()
            tot_v = 0.0
            n_v = 0
            with torch.no_grad():
                for batch in val_loader:
                    batch = {k: v.to(self.device) for k, v in batch.items()}
                    tot_v += float(model(**batch).loss.item())
                    n_v += 1
            val_loss = tot_v / max(1, n_v)

        adapter_dir = output_dir / "adapter"
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        summary = {
            "base_model": base_model_name,
            "adapter_dir": str(adapter_dir),
            "steps": step,
            "trainable_params": trainable,
            "total_params": total,
            "val_loss": None if val_loss is None else round(val_loss, 5),
        }
        write_json(summary, output_dir / "lora_summary.json")
        return summary

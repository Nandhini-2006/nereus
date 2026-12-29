"""Custom causal LM trainer: AMP, grad accum, clipping, eval, atomic resume, OOM guard."""

from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from neuromind.data.dataset import BinaryTokenDataset
from neuromind.model.config import NeuroMindConfig
from neuromind.model.transformer import NeuroMindLM
from neuromind.training.callbacks import CsvHistoryWriter, EarlyStopping
from neuromind.training.metrics import RunningAverage, safe_perplexity
from neuromind.training.optimizer import build_adamw
from neuromind.training.schedulers import WarmupCosineScheduler
from neuromind.utils.checkpoints import CheckpointManager
from neuromind.utils.hardware import estimate_training_memory_mib, resolve_device_and_precision
from neuromind.utils.logging_utils import JsonlMetricsLogger, get_logger
from neuromind.utils.memory import (
    clear_memory,
    format_memory_snapshot,
    get_memory_snapshot,
    is_oom_error,
    suggest_oom_recovery,
)
from neuromind.utils.reproducibility import set_seed

logger = get_logger("neuromind.trainer.scratch")


def _infinite_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


class ScratchTrainer:
    """Trains NeuroMindLM from scratch on pretokenized `.bin` shards."""

    def __init__(self, train_cfg: dict[str, Any], model_cfg: NeuroMindConfig) -> None:
        self.cfg = train_cfg
        self.model_cfg = model_cfg
        self.device, self.precision = resolve_device_and_precision(
            str(train_cfg.get("device", "auto")),
            str(train_cfg.get("precision", "auto")),
        )
        set_seed(int(train_cfg.get("seed", 42)))

        self.model = NeuroMindLM(model_cfg).to(self.device)
        self.optimizer = build_adamw(
            self.model,
            learning_rate=float(train_cfg.get("learning_rate", 5e-4)),
            weight_decay=float(train_cfg.get("weight_decay", 0.1)),
            beta1=float(train_cfg.get("beta1", 0.9)),
            beta2=float(train_cfg.get("beta2", 0.95)),
            device=self.device,
        )
        self.scheduler = WarmupCosineScheduler(
            max_lr=float(train_cfg.get("learning_rate", 5e-4)),
            min_lr=float(train_cfg.get("min_lr", 5e-5)),
            warmup_steps=int(train_cfg.get("warmup_steps", 10)),
            max_steps=int(train_cfg.get("max_steps", 50)),
        )
        use_scaler = self.device.startswith("cuda") and self.precision == "fp16"
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        self.ckpt_manager = CheckpointManager(
            output_dir=train_cfg.get("output_dir", "checkpoints/scratch/run"),
            max_to_keep=int(train_cfg.get("max_checkpoints", 3)),
        )
        run_name = str(train_cfg.get("run_name", "scratch_run"))
        log_dir = Path(train_cfg.get("log_dir", "artifacts/logs"))
        self.jsonl_logger = JsonlMetricsLogger(log_dir / f"{run_name}.jsonl")
        self.csv_writer = CsvHistoryWriter(log_dir / f"{run_name}.csv")
        self.early_stopping = EarlyStopping(
            patience=int(train_cfg.get("early_stopping_patience", 0))
        )

    def _autocast_ctx(self):
        if self.device.startswith("cuda") and self.precision in ("fp16", "bf16"):
            dtype = torch.float16 if self.precision == "fp16" else torch.bfloat16
            return torch.amp.autocast(device_type="cuda", dtype=dtype)
        return contextlib.nullcontext()

    def _build_dataloaders(self) -> tuple[DataLoader, DataLoader | None]:
        data_dir = Path(self.cfg.get("data_dir", "data/tokenized"))
        seq_len = int(self.cfg.get("seq_len", self.model_cfg.max_seq_len))
        batch_size = int(self.cfg.get("batch_size", 4))
        pin = bool(self.cfg.get("pin_memory", False)) and self.device.startswith("cuda")

        train_ds = BinaryTokenDataset(data_dir / "train.bin", seq_len=seq_len)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=int(self.cfg.get("num_workers", 0)),
            pin_memory=pin,
        )

        val_bin = data_dir / "val.bin"
        val_loader = None
        if val_bin.exists():
            try:
                val_ds = BinaryTokenDataset(val_bin, seq_len=seq_len)
                val_loader = DataLoader(
                    val_ds,
                    batch_size=batch_size,
                    shuffle=False,
                    drop_last=False,
                    num_workers=0,
                    pin_memory=pin,
                )
            except ValueError as exc:
                logger.warning("Validation shard unusable for seq_len=%d: %s", seq_len, exc)
        return train_loader, val_loader

    @torch.no_grad()
    def evaluate(self, val_loader: DataLoader | None, eval_steps: int = 20) -> float:
        if val_loader is None:
            return float("nan")
        self.model.eval()
        avg = RunningAverage()
        for i, (x, y) in enumerate(val_loader):
            if i >= eval_steps:
                break
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            with self._autocast_ctx():
                out = self.model(x, labels=y)
                loss = out["loss"]
            avg.update(float(loss.item()))
        self.model.train()
        return avg.avg

    def resume_if_available(self, resume_path: str | Path | None = None) -> int:
        target = Path(resume_path) if resume_path else self.ckpt_manager.find_latest()
        if target is None or not target.exists():
            return 0
        logger.info("Resuming from checkpoint: %s", target)
        payload = self.ckpt_manager.load(target, device=self.device)
        self.model.load_state_dict(payload["model_state_dict"])
        if payload.get("optimizer_state_dict"):
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        if payload.get("scheduler_state"):
            self.scheduler.load_state_dict(payload["scheduler_state"])
        if payload.get("scaler_state_dict") and self.scaler.is_enabled():
            self.scaler.load_state_dict(payload["scaler_state_dict"])
        return int(payload.get("step", 0))

    def train(self, resume: bool = False, resume_path: str | Path | None = None) -> dict[str, Any]:
        params = self.model.count_parameters(trainable_only=True)
        mem_est = estimate_training_memory_mib(
            num_params=params,
            batch_size=int(self.cfg.get("batch_size", 4)),
            seq_len=int(self.cfg.get("seq_len", self.model_cfg.max_seq_len)),
            n_layers=self.model_cfg.n_layers,
            d_model=self.model_cfg.d_model,
            n_heads=self.model_cfg.n_heads,
            precision=self.precision,
            grad_checkpointing=self.model_cfg.gradient_checkpointing,
        )
        logger.info(
            "Starting scratch training: model=%s params=%.2fM device=%s precision=%s est_mem=%.0fMiB",
            self.model_cfg.name,
            params / 1e6,
            self.device,
            self.precision,
            mem_est["total_estimated_mib"],
        )

        train_loader, val_loader = self._build_dataloaders()
        train_iter = _infinite_loader(train_loader)

        start_step = self.resume_if_available(resume_path) if resume else 0
        max_steps = int(self.cfg.get("max_steps", 50))
        grad_accum = max(1, int(self.cfg.get("grad_accum_steps", 1)))
        log_interval = max(1, int(self.cfg.get("log_interval", 10)))
        eval_interval = max(1, int(self.cfg.get("eval_interval", 25)))
        eval_steps = max(1, int(self.cfg.get("eval_steps", 10)))
        save_interval = max(1, int(self.cfg.get("save_interval", 50)))
        max_grad_norm = float(self.cfg.get("max_grad_norm", 1.0))

        running_loss = RunningAverage()
        tokens_processed = 0
        t_window = time.perf_counter()
        last_val_loss = float("nan")
        best_val_loss = float("inf")
        final_step = start_step

        self.model.train()
        try:
            for step in range(start_step, max_steps):
                lr = self.scheduler.set_lr(self.optimizer, step)
                self.optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0

                for _ in range(grad_accum):
                    x, y = next(train_iter)
                    x = x.to(self.device, non_blocking=True)
                    y = y.to(self.device, non_blocking=True)
                    tokens_processed += int(x.numel())
                    with self._autocast_ctx():
                        out = self.model(x, labels=y)
                        loss = out["loss"] / grad_accum
                    self.scaler.scale(loss).backward()
                    step_loss += float(loss.item())

                self.scaler.unscale_(self.optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm))
                self.scaler.step(self.optimizer)
                self.scaler.update()

                running_loss.update(step_loss)
                current_step = step + 1
                final_step = current_step

                if current_step % log_interval == 0 or current_step == max_steps:
                    dt = max(1e-6, time.perf_counter() - t_window)
                    tok_s = tokens_processed / dt
                    tr_loss = running_loss.avg
                    snap = get_memory_snapshot(self.device)
                    logger.info(
                        "step %d/%d | train_loss=%.4f | ppl=%.2f | lr=%.2e | grad=%.2f | %.0f tok/s | %s",
                        current_step,
                        max_steps,
                        tr_loss,
                        safe_perplexity(tr_loss),
                        lr,
                        grad_norm,
                        tok_s,
                        format_memory_snapshot(snap),
                    )
                    rec = {
                        "step": current_step,
                        "train_loss": round(tr_loss, 5),
                        "train_ppl": round(safe_perplexity(tr_loss), 3),
                        "lr": lr,
                        "grad_norm": round(grad_norm, 4),
                        "tokens_per_sec": round(tok_s, 1),
                        **snap,
                    }
                    self.jsonl_logger.log({"event": "train", **rec})
                    self.csv_writer.write(rec)
                    running_loss.reset()
                    tokens_processed = 0
                    t_window = time.perf_counter()

                should_eval = current_step % eval_interval == 0 or current_step == max_steps
                is_best = False
                should_stop = False
                if should_eval:
                    last_val_loss = self.evaluate(val_loader, eval_steps=eval_steps)
                    if last_val_loss == last_val_loss:  # not NaN
                        is_best, should_stop = self.early_stopping.step(last_val_loss)
                        if is_best:
                            best_val_loss = last_val_loss
                    logger.info(
                        "EVAL step %d | val_loss=%.4f | val_ppl=%.2f | best=%.4f",
                        current_step,
                        last_val_loss,
                        safe_perplexity(last_val_loss),
                        best_val_loss,
                    )
                    self.jsonl_logger.log(
                        {
                            "event": "eval",
                            "step": current_step,
                            "val_loss": None if last_val_loss != last_val_loss else round(last_val_loss, 5),
                            "val_ppl": None if last_val_loss != last_val_loss else round(safe_perplexity(last_val_loss), 3),
                        }
                    )

                if current_step % save_interval == 0 or should_eval or current_step == max_steps:
                    val_to_save = None if last_val_loss != last_val_loss else last_val_loss
                    self.ckpt_manager.save(
                        model=self.model,
                        optimizer=self.optimizer,
                        scheduler_state=self.scheduler.state_dict(),
                        scaler=self.scaler if self.scaler.is_enabled() else None,
                        step=current_step,
                        val_loss=val_to_save,
                        model_config=self.model_cfg.to_dict(),
                        extra={"precision": self.precision, "device": self.device},
                        is_best=is_best,
                    )

                if should_stop:
                    logger.info("Early stopping triggered at step %d", current_step)
                    break

        except RuntimeError as exc:
            if is_oom_error(exc):
                clear_memory()
                rec = suggest_oom_recovery(
                    int(self.cfg.get("batch_size", 4)),
                    grad_accum,
                )
                logger.error("Out of memory encountered! Suggested recovery config: %s", rec)
                raise RuntimeError(f"Training OOM. Try: {rec}") from exc
            raise

        return {
            "final_step": final_step,
            "best_val_loss": None if best_val_loss == float("inf") else round(best_val_loss, 5),
            "last_val_loss": None if last_val_loss != last_val_loss else round(last_val_loss, 5),
            "device": self.device,
            "precision": self.precision,
            "params": params,
            "output_dir": str(self.ckpt_manager.output_dir),
        }

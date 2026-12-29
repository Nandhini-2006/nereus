"""Atomic checkpoint saving, loading, rotating retention, and best-model tracking."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from neuromind.utils.io_utils import read_json, write_json
from neuromind.utils.logging_utils import get_logger
from neuromind.utils.security import verify_sha256_sidecar, write_sha256_sidecar

logger = get_logger("neuromind.checkpoints")


class CheckpointManager:
    """Manages atomic checkpoints (`latest.pt`, `best.pt`, `step_*.pt`) with cleanup."""

    def __init__(self, output_dir: str | Path, max_to_keep: int = 3) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_to_keep = max(1, max_to_keep)
        self.state_file = self.output_dir / "checkpoint_state.json"

    def _atomic_save(self, payload: dict[str, Any], target: Path) -> Path:
        tmp = target.with_suffix(target.suffix + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, target)
        write_sha256_sidecar(target)
        return target

    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None,
        scheduler_state: dict[str, Any] | None,
        scaler: Any | None,
        step: int,
        val_loss: float | None,
        model_config: dict[str, Any],
        extra: dict[str, Any] | None = None,
        is_best: bool = False,
    ) -> Path:
        payload: dict[str, Any] = {
            "step": int(step),
            "val_loss": None if val_loss is None else float(val_loss),
            "model_config": model_config,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state": scheduler_state,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "extra": extra or {},
        }
        step_path = self.output_dir / f"step_{step:07d}.pt"
        self._atomic_save(payload, step_path)
        self._atomic_save(payload, self.output_dir / "latest.pt")

        if is_best:
            self._atomic_save(payload, self.output_dir / "best.pt")

        meta = self.load_meta()
        meta["latest_step"] = step
        meta["latest_path"] = str(step_path)
        if is_best and val_loss is not None:
            meta["best_step"] = step
            meta["best_val_loss"] = float(val_loss)
            meta["best_path"] = str(self.output_dir / "best.pt")
        write_json(meta, self.state_file)
        self._prune_old_steps()
        return step_path

    def _prune_old_steps(self) -> None:
        ckpts = sorted(self.output_dir.glob("step_*.pt"))
        while len(ckpts) > self.max_to_keep:
            oldest = ckpts.pop(0)
            try:
                oldest.unlink()
                sidecar = oldest.with_suffix(oldest.suffix + ".sha256")
                if sidecar.exists():
                    sidecar.unlink()
            except OSError:
                logger.warning("Could not delete old checkpoint: %s", oldest)

    def load_meta(self) -> dict[str, Any]:
        if self.state_file.exists():
            return read_json(self.state_file)
        return {}

    def find_latest(self) -> Path | None:
        latest = self.output_dir / "latest.pt"
        if latest.exists():
            return latest
        ckpts = sorted(self.output_dir.glob("step_*.pt"))
        return ckpts[-1] if ckpts else None

    def find_best(self) -> Path | None:
        best = self.output_dir / "best.pt"
        if best.exists():
            return best
        return self.find_latest()

    @staticmethod
    def load(
        path: str | Path,
        device: str | torch.device = "cpu",
        require_checksum: bool = False,
    ) -> dict[str, Any]:
        ckpt_path = Path(path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        verify_sha256_sidecar(ckpt_path, require_sidecar=require_checksum)
        # NOTE: Full optimizer-state checkpoints require weights_only=False; only load trusted local files
        # verified by SHA-256 sidecar checksums. For weights-only sharing, use `save_safetensors`.
        return torch.load(ckpt_path, map_location=device, weights_only=False)

    @staticmethod
    def save_safetensors(model: torch.nn.Module, path: str | Path) -> Path:
        """Export pure model weights safely using safetensors (zero pickle execution risk)."""
        from safetensors.torch import save_file

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Handle tied weights cleanly by cloning shared tensors
        tensors: dict[str, torch.Tensor] = {}
        seen: set[int] = set()
        for k, v in model.state_dict().items():
            t = v.detach().cpu().contiguous()
            if t.data_ptr() in seen:
                continue
            seen.add(t.data_ptr())
            tensors[k] = t
        save_file(tensors, str(out))
        write_sha256_sidecar(out)
        return out

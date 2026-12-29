"""Runtime memory tracking, cleanup, and safe OOM guard utilities."""

from __future__ import annotations

import gc
from typing import Any

try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover
    psutil = None

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


def get_memory_snapshot(device: str = "cpu") -> dict[str, float]:
    """Return current process RAM and GPU VRAM stats in MiB."""
    snap: dict[str, float] = {}
    if psutil is not None:
        proc = psutil.Process()
        snap["process_ram_mib"] = round(proc.memory_info().rss / (1024**2), 1)
        snap["system_ram_avail_mib"] = round(psutil.virtual_memory().available / (1024**2), 1)
    if device.startswith("cuda") and torch is not None and torch.cuda.is_available():
        snap["vram_allocated_mib"] = round(torch.cuda.memory_allocated() / (1024**2), 1)
        snap["vram_reserved_mib"] = round(torch.cuda.memory_reserved() / (1024**2), 1)
        snap["vram_peak_mib"] = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    return snap


def reset_peak_memory(device: str = "cpu") -> None:
    if device.startswith("cuda") and torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def clear_memory() -> None:
    """Force garbage collection and release cached CUDA blocks."""
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def format_memory_snapshot(snap: dict[str, float]) -> str:
    parts = [f"{k}={v:.1f}MiB" for k, v in snap.items()]
    return " | ".join(parts)


def is_oom_error(exc: BaseException) -> bool:
    """Check whether an exception represents CUDA or CPU OOM."""
    msg = str(exc).lower()
    if torch is not None and hasattr(torch.cuda, "OutOfMemoryError"):
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    return isinstance(exc, MemoryError) or "out of memory" in msg or "cuda error: out of memory" in msg


def suggest_oom_recovery(batch_size: int, grad_accum_steps: int) -> dict[str, Any]:
    """Propose halving micro-batch while doubling gradient accumulation."""
    new_bs = max(1, batch_size // 2)
    new_accum = grad_accum_steps * max(1, batch_size // new_bs)
    return {
        "batch_size": new_bs,
        "grad_accum_steps": new_accum,
        "gradient_checkpointing": True,
    }

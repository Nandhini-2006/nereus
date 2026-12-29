"""Hardware inspection, CUDA capability checks, and VRAM/RAM budget estimator."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass
from typing import Any

try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover
    psutil = None

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


@dataclass
class HardwareReport:
    os_platform: str
    python_version: str
    cpu_name: str
    logical_cpus: int
    ram_total_gib: float
    ram_available_gib: float
    disk_free_gib: float
    torch_version: str
    cuda_built: str | None
    cuda_available: bool
    gpu_name: str | None
    gpu_vram_total_mib: float
    gpu_vram_free_mib: float
    gpu_compute_capability: str | None
    bf16_supported: bool
    fp16_supported: bool
    recommended_device: str
    recommended_precision: str
    recommended_max_scratch_params_m: float
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _get_cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or "Unknown CPU"


def _get_ram_gib() -> tuple[float, float]:
    if psutil is not None:
        vm = psutil.virtual_memory()
        return vm.total / (1024**3), vm.available / (1024**3)
    if sys.platform == "win32":
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return stat.ullTotalPhys / (1024**3), stat.ullAvailPhys / (1024**3)
    return 0.0, 0.0


def audit_hardware(disk_path: str = ".") -> HardwareReport:
    """Inspect CPU, RAM, GPU, VRAM, PyTorch build, and recommend safe defaults."""
    notes: list[str] = []
    ram_total, ram_avail = _get_ram_gib()
    disk_free = shutil.disk_usage(disk_path).free / (1024**3)

    torch_ver = torch.__version__ if torch is not None else "not-installed"
    cuda_built = torch.version.cuda if torch is not None else None
    cuda_avail = bool(torch is not None and torch.cuda.is_available())

    gpu_name: str | None = None
    vram_total = 0.0
    vram_free = 0.0
    cc_str: str | None = None
    bf16_ok = False
    fp16_ok = False

    if cuda_avail and torch is not None:
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        vram_total = props.total_memory / (1024**2)
        try:
            free_b, _ = torch.cuda.mem_get_info(0)
            vram_free = free_b / (1024**2)
        except Exception:
            vram_free = vram_total * 0.85
        cc_str = f"{props.major}.{props.minor}"
        bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        fp16_ok = props.major >= 6
        rec_device = "cuda"
        rec_precision = "bf16" if bf16_ok else ("fp16" if fp16_ok else "fp32")
    else:
        rec_device = "cpu"
        rec_precision = "fp32"
        if torch is not None and cuda_built is None:
            notes.append(
                "Installed PyTorch is CPU-only. Install CUDA-enabled PyTorch "
                "(see requirements-cuda.txt) to utilize an NVIDIA GPU."
            )

    if cuda_avail and vram_total <= 2500:
        rec_max_m = 30.0
        notes.append(
            f"Limited VRAM ({vram_total:.0f} MiB): keep from-scratch models <= ~15M (comfortable) "
            "or ~30M (with gradient checkpointing + FP16 AMP). Use LoRA for larger pretrained models."
        )
    elif cuda_avail and vram_total <= 6500:
        rec_max_m = 120.0
    elif cuda_avail:
        rec_max_m = 350.0
    else:
        rec_max_m = 15.0
        notes.append("Running on CPU: prefer micro (~5M) or small (~14M) models for experiments.")

    if ram_avail < 4.0:
        notes.append(
            f"Low free system RAM ({ram_avail:.2f} GiB available). Close background apps "
            "before loading large corpora, embeddings, or training runs."
        )
    if disk_free < 10.0:
        notes.append(f"Low disk space ({disk_free:.1f} GiB free).")

    return HardwareReport(
        os_platform=platform.platform(),
        python_version=platform.python_version(),
        cpu_name=_get_cpu_name(),
        logical_cpus=os.cpu_count() or 1,
        ram_total_gib=round(ram_total, 2),
        ram_available_gib=round(ram_avail, 2),
        disk_free_gib=round(disk_free, 2),
        torch_version=torch_ver,
        cuda_built=cuda_built,
        cuda_available=cuda_avail,
        gpu_name=gpu_name,
        gpu_vram_total_mib=round(vram_total, 1),
        gpu_vram_free_mib=round(vram_free, 1),
        gpu_compute_capability=cc_str,
        bf16_supported=bf16_ok,
        fp16_supported=fp16_ok,
        recommended_device=rec_device,
        recommended_precision=rec_precision,
        recommended_max_scratch_params_m=rec_max_m,
        notes=notes,
    )


def estimate_training_memory_mib(
    num_params: int,
    batch_size: int,
    seq_len: int,
    n_layers: int,
    d_model: int,
    n_heads: int,
    precision: str = "fp16",
    optimizer: str = "adamw",
    grad_checkpointing: bool = False,
) -> dict[str, float]:
    """Approximate VRAM/RAM footprint in MiB for decoder-only LM training."""
    if precision in ("fp16", "bf16"):
        param_bytes = num_params * 4  # FP32 master weights
        weight_cache_bytes = num_params * 2
        grad_bytes = num_params * 2
        act_elem_bytes = 2
    else:
        param_bytes = num_params * 4
        weight_cache_bytes = 0
        grad_bytes = num_params * 4
        act_elem_bytes = 4

    opt_bytes = num_params * (8 if optimizer == "adamw" else 4)
    # Approximate activation memory per token per layer (with/without checkpointing)
    ckpt_factor = 0.25 if grad_checkpointing else 1.0
    layer_act = batch_size * seq_len * d_model * (12 + 2 * n_heads * seq_len / max(d_model, 1))
    act_bytes = n_layers * layer_act * act_elem_bytes * ckpt_factor
    cuda_overhead_mib = 320.0

    static_mib = (param_bytes + weight_cache_bytes + grad_bytes + opt_bytes) / (1024**2)
    act_mib = act_bytes / (1024**2)
    return {
        "weights_fp32_mib": round(param_bytes / (1024**2), 1),
        "weights_cache_mib": round(weight_cache_bytes / (1024**2), 1),
        "gradients_mib": round(grad_bytes / (1024**2), 1),
        "optimizer_mib": round(opt_bytes / (1024**2), 1),
        "static_mib": round(static_mib, 1),
        "activations_mib": round(act_mib, 1),
        "cuda_overhead_mib": cuda_overhead_mib,
        "total_estimated_mib": round(static_mib + act_mib + cuda_overhead_mib, 1),
    }


def resolve_device_and_precision(
    device_pref: str = "auto",
    precision_pref: str = "auto",
) -> tuple[str, str]:
    """Resolve user config preferences safely against current hardware."""
    has_cuda = bool(torch is not None and torch.cuda.is_available())
    if device_pref == "auto":
        device = "cuda" if has_cuda else "cpu"
    elif device_pref == "cuda" and not has_cuda:
        device = "cpu"
    else:
        device = device_pref

    if precision_pref == "auto":
        if device == "cuda" and torch is not None:
            if getattr(torch.cuda, "is_bf16_supported", lambda: False)():
                precision = "bf16"
            else:
                precision = "fp16"
        else:
            precision = "fp32"
    else:
        precision = precision_pref
        if device == "cpu" and precision in ("fp16", "bf16"):
            precision = "fp32"
        if device == "cuda" and precision == "bf16" and torch is not None:
            if not getattr(torch.cuda, "is_bf16_supported", lambda: False)():
                precision = "fp16"
    return device, precision

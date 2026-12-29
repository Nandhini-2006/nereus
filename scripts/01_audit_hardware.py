"""Audit hardware, PyTorch CUDA availability, and VRAM/RAM budgets for all model configs."""

from __future__ import annotations

import json
from pathlib import Path

from neuromind.model.config import NeuroMindConfig
from neuromind.utils.hardware import audit_hardware, estimate_training_memory_mib
from neuromind.utils.io_utils import write_json


def main() -> None:
    report = audit_hardware()
    print("=== NeuroMind Hardware Audit ===")
    print(json.dumps(report.to_dict(), indent=2))

    model_dir = Path("configs/model")
    if model_dir.exists():
        print("\n=== Estimated Training Memory (FP16 AMP on CUDA / FP32 on CPU) ===")
        for yaml_path in sorted(model_dir.glob("*.yaml")):
            cfg = NeuroMindConfig.from_yaml(yaml_path)
            params = cfg.estimate_params()
            est = estimate_training_memory_mib(
                num_params=params,
                batch_size=4 if params < 20_000_000 else 2,
                seq_len=cfg.max_seq_len,
                n_layers=cfg.n_layers,
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                precision=report.recommended_precision,
                grad_checkpointing=cfg.gradient_checkpointing,
            )
            print(
                f"  {cfg.name:22s} | params={params/1e6:5.2f}M | "
                f"static={est['static_mib']:6.1f} MiB | act={est['activations_mib']:5.1f} MiB | "
                f"total~={est['total_estimated_mib']:6.1f} MiB (grad_ckpt={cfg.gradient_checkpointing})"
            )

    write_json(report.to_dict(), "artifacts/logs/hardware_audit.json")


if __name__ == "__main__":
    main()

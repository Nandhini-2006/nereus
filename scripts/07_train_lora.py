"""Domain-adapt a pretrained biomedical or general causal LM (BioGPT / GPT-2) with LoRA."""

from __future__ import annotations

import argparse
import json

from neuromind.config import apply_dot_overrides, load_yaml
from neuromind.training import LoRATrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune a pretrained HF causal LM.")
    parser.add_argument("--config", default="configs/training/lora_biogpt.yaml")
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()

    cfg = apply_dot_overrides(load_yaml(args.config), args.override)
    summary = LoRATrainer(cfg).train()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

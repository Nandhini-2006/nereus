"""Stage 2 GPT-1 discriminative fine-tuning CLI (Radford et al., 2018, Eq. 3-5)."""

from __future__ import annotations

import argparse
import json

from neuromind.config import apply_dot_overrides, load_yaml
from neuromind.model.config import NeuroMindConfig
from neuromind.training.gpt1_finetuner import GPT1FineTuner


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune NeuroMind on a GPT-1 downstream neurological task.")
    parser.add_argument("--config", default="configs/training/gpt1_finetune.yaml")
    parser.add_argument("--task", choices=["classification", "evidence", "entailment", "similarity", "multiple_choice"], default=None)
    parser.add_argument("--no-pretrain", action="store_true", help="Ablation: train from random init.")
    parser.add_argument("--layers", type=int, default=None, help="Partial layer transfer k (Fig. 2 left).")
    parser.add_argument("--aux-lambda", type=float, default=None, help="Auxiliary LM weight lambda (Eq. 5).")
    parser.add_argument("--model-config", default="configs/model/neuromind_gpt1_mini.yaml")
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()

    cfg = apply_dot_overrides(load_yaml(args.config), args.override)
    if args.task:
        cfg["task"] = args.task
    fallback_cfg = NeuroMindConfig.from_yaml(args.model_config) if args.model_config else None

    trainer = GPT1FineTuner(cfg, model_cfg=fallback_cfg)
    summary = trainer.train(
        use_pretrained=not args.no_pretrain,
        layers_to_transfer=args.layers,
        aux_lm_lambda=args.aux_lambda,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Train the custom NeuroMind decoder-only Transformer from scratch."""

from __future__ import annotations

import argparse
import json

from neuromind.config import apply_dot_overrides, load_yaml
from neuromind.model.config import NeuroMindConfig
from neuromind.tokenizer import NeuroTokenizer
from neuromind.training import ScratchTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NeuroMindLM from scratch.")
    parser.add_argument("--config", default="configs/training/scratch_small.yaml")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint.")
    parser.add_argument("--resume-path", default=None)
    parser.add_argument("--override", action="append", default=[], help="Override key=value.")
    args = parser.parse_args()

    train_cfg = apply_dot_overrides(load_yaml(args.config), args.override)
    model_cfg = NeuroMindConfig.from_yaml(train_cfg["model_config"])

    # Align vocab_size automatically to the trained tokenizer if present
    tok_dir = train_cfg.get("tokenizer_dir")
    if tok_dir:
        try:
            tok = NeuroTokenizer.load(tok_dir)
            if tok.vocab_size != model_cfg.vocab_size:
                model_cfg.vocab_size = tok.vocab_size
        except FileNotFoundError:
            pass

    trainer = ScratchTrainer(train_cfg=train_cfg, model_cfg=model_cfg)
    summary = trainer.train(resume=args.resume, resume_path=args.resume_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Run comparative NeuroMind evaluation (perplexity, QA, factuality, citations, hallucination)."""

from __future__ import annotations

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from neuromind.config import load_yaml
from neuromind.data.dataset import BinaryTokenDataset
from neuromind.evaluation import BenchmarkSuite, compute_dataset_perplexity, generate_markdown_report
from neuromind.inference import NeuroMindEngine
from neuromind.schemas import QAExample
from neuromind.utils.io_utils import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NeuroMind models and RAG independently.")
    parser.add_argument("--config", default="configs/eval/default_eval.yaml")
    parser.add_argument("--checkpoint", default=None, help="Path to scratch checkpoint (.pt).")
    parser.add_argument("--tokenizer-dir", default="artifacts/tokenizer")
    parser.add_argument("--val-bin", default="data/tokenized/val.bin")
    parser.add_argument("--hf-model", default=None, help="Optional pretrained HF model ID.")
    parser.add_argument("--lora-dir", default=None, help="Optional LoRA adapter directory.")
    parser.add_argument("--rag-dir", default="data/rag_index")
    parser.add_argument("--report-name", default="eval_report")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    examples = [QAExample.from_dict(r) for r in read_jsonl(cfg["benchmark_jsonl"])]
    examples = examples[: int(cfg.get("max_eval_samples", 40))]

    engine = NeuroMindEngine(device="auto", precision="auto")
    ppl_stats = {}
    modes_to_run = []

    if Path(args.rag_dir).exists():
        engine.load_rag(args.rag_dir, use_hybrid_rrf=True)
        modes_to_run.append("rag_only")

    if args.checkpoint and Path(args.checkpoint).exists():
        engine.load_scratch(args.checkpoint, args.tokenizer_dir)
        modes_to_run.append("llm_only")
        if engine.rag is not None:
            modes_to_run.append("llm_plus_rag")
        if Path(args.val_bin).exists() and engine.scratch_model is not None:
            try:
                ds = BinaryTokenDataset(args.val_bin, seq_len=min(256, engine.scratch_model.config.max_seq_len))
                loader = DataLoader(ds, batch_size=2, shuffle=False)
                ppl = compute_dataset_perplexity(engine.scratch_model, loader, device=engine.device)
                ppl_stats[engine.active_model_label] = {"split": "val", **ppl}
            except ValueError:
                pass
    elif args.hf_model:
        engine.load_hf(args.hf_model, adapter_path=args.lora_dir)
        modes_to_run.append("llm_only")
        if engine.rag is not None:
            modes_to_run.append("llm_plus_rag")

    suite = BenchmarkSuite(engine)
    gen_cfg = cfg.get("generation", {})
    mode_results = [
        suite.run_mode(
            examples,
            mode=m,
            max_new_tokens=int(gen_cfg.get("max_new_tokens", 120)),
            temperature=float(gen_cfg.get("temperature", 0.2)),
        )
        for m in modes_to_run
    ]

    md_path, json_path = generate_markdown_report(
        mode_results=mode_results,
        output_dir=cfg.get("output_dir", "artifacts/reports"),
        perplexity_stats=ppl_stats,
        report_name=args.report_name,
    )
    print(f"Saved evaluation report:\n  Markdown: {md_path}\n  JSON:     {json_path}")


if __name__ == "__main__":
    main()

"""CLI inference script supporting scratch NeuroMindLM, HF/LoRA, and optional RAG."""

from __future__ import annotations

import argparse
from pathlib import Path

from neuromind.inference import NeuroMindEngine, format_result_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate neurological answers with NeuroMind.")
    parser.add_argument("--query", required=True, help="Neurological question or prompt.")
    parser.add_argument("--mode", choices=["llm_only", "rag_only", "llm_plus_rag"], default="llm_plus_rag")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--tokenizer-dir", default="artifacts/tokenizer")
    parser.add_argument("--hf-model", default=None)
    parser.add_argument("--lora-dir", default=None)
    parser.add_argument("--rag-dir", default="data/rag_index")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--disease", default="all")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.3)
    args = parser.parse_args()

    engine = NeuroMindEngine(device="auto", precision="auto")
    if args.mode in ("rag_only", "llm_plus_rag"):
        engine.load_rag(args.rag_dir, use_hybrid_rrf=True)

    if args.mode in ("llm_only", "llm_plus_rag"):
        if args.checkpoint and Path(args.checkpoint).exists():
            engine.load_scratch(args.checkpoint, args.tokenizer_dir)
        elif args.hf_model:
            engine.load_hf(args.hf_model, adapter_path=args.lora_dir)
        else:
            raise ValueError("Provide --checkpoint (scratch) or --hf-model for LLM generation modes.")

    res = engine.answer(
        query=args.query,
        mode=args.mode,
        top_k=args.top_k,
        disease_filter=args.disease,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )
    print(format_result_markdown(res))


if __name__ == "__main__":
    main()

"""Unified inference orchestrator supporting scratch NeuroMindLM, HF/LoRA, and decoupled RAG."""

from __future__ import annotations

import time
from pathlib import Path

from neuromind.constants import MEDICAL_DISCLAIMER
from neuromind.inference.safety import check_query_safety
from neuromind.model.config import NeuroMindConfig
from neuromind.model.generation import generate_text
from neuromind.model.hf_adapter import HFLMAdapter
from neuromind.model.transformer import NeuroMindLM
from neuromind.rag.pipeline import RAGPipeline
from neuromind.schemas import GenerationResult
from neuromind.tokenizer.wrapper import NeuroTokenizer
from neuromind.utils.checkpoints import CheckpointManager
from neuromind.utils.hardware import resolve_device_and_precision


class NeuroMindEngine:
    """Runs `llm_only`, `rag_only`, or `llm_plus_rag` using any loaded backend."""

    def __init__(
        self,
        device: str = "auto",
        precision: str = "auto",
    ) -> None:
        self.device, self.precision = resolve_device_and_precision(device, precision)
        self.scratch_model: NeuroMindLM | None = None
        self.scratch_tokenizer: NeuroTokenizer | None = None
        self.hf_adapter: HFLMAdapter | None = None
        self.rag: RAGPipeline | None = None
        self.active_model_label: str = "none"

    def load_scratch(self, checkpoint_path: str | Path, tokenizer_dir: str | Path) -> None:
        payload = CheckpointManager.load(checkpoint_path, device=self.device)
        cfg = NeuroMindConfig.from_dict(payload["model_config"])
        model = NeuroMindLM(cfg).to(self.device)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        self.scratch_model = model
        self.scratch_tokenizer = NeuroTokenizer.load(tokenizer_dir)
        self.hf_adapter = None
        self.active_model_label = f"NeuroMind-scratch ({cfg.name})"

    def load_hf(self, model_name: str, adapter_path: str | Path | None = None) -> None:
        self.hf_adapter = HFLMAdapter(
            model_name_or_path=model_name,
            adapter_path=adapter_path,
            device=self.device,
            precision=self.precision,
        )
        self.scratch_model = None
        self.scratch_tokenizer = None
        label = f"{model_name}+LoRA" if adapter_path else model_name
        self.active_model_label = label

    def load_rag(self, index_dir: str | Path, use_hybrid_rrf: bool = True) -> None:
        self.rag = RAGPipeline.from_index_dir(
            index_dir=index_dir,
            device="cpu",
            use_hybrid_rrf=use_hybrid_rrf,
        )

    def _generate_raw(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.3,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
    ) -> tuple[str, int]:
        if self.hf_adapter is not None:
            return self.hf_adapter.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
        if self.scratch_model is not None and self.scratch_tokenizer is not None:
            return generate_text(
                model=self.scratch_model,
                tokenizer=self.scratch_tokenizer,
                prompt=prompt,
                device=self.device,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
        raise RuntimeError("No language model loaded in NeuroMindEngine.")

    def answer(
        self,
        query: str,
        mode: str = "llm_plus_rag",
        top_k: int = 4,
        disease_filter: str | None = None,
        evidence_filter: list[str] | None = None,
        max_new_tokens: int = 128,
        temperature: float = 0.3,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
    ) -> GenerationResult:
        t0 = time.perf_counter()
        warnings = check_query_safety(query)

        passages = []
        citations = []
        evidence_summary = ""
        prompt = query
        answer_text = ""
        tokens_gen = 0
        model_label = self.active_model_label

        if mode in ("rag_only", "llm_plus_rag"):
            if self.rag is None:
                raise RuntimeError(f"Mode '{mode}' requires a loaded RAG index.")
            rag_out = self.rag.query(
                question=query,
                top_k=top_k,
                disease_filter=disease_filter,
                evidence_filter=evidence_filter,
            )
            passages = rag_out["passages"]
            citations = rag_out["citations"]
            evidence_summary = str(rag_out["evidence_summary"])
            if mode == "rag_only":
                answer_text = str(rag_out["extractive_answer"])
                model_label = "extractive_rag_only"
            else:
                if self.scratch_model is not None and self.scratch_tokenizer is not None:
                    prompt = self.scratch_tokenizer.format_rag_prompt(query, str(rag_out["context"]))
                else:
                    prompt = str(rag_out["prompt"])

        if mode in ("llm_only", "llm_plus_rag"):
            answer_text, tokens_gen = self._generate_raw(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
            if not answer_text:
                answer_text = "(Model produced an empty response; check training steps or prompt.)"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return GenerationResult(
            query=query,
            answer=answer_text,
            mode=mode,
            model_name=model_label,
            citations=citations,
            passages=passages,
            evidence_summary=evidence_summary,
            latency_ms=latency_ms,
            tokens_generated=tokens_gen,
            disclaimer=MEDICAL_DISCLAIMER,
            warnings=warnings,
        )

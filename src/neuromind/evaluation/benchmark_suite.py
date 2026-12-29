"""Comparative benchmark suite evaluating LLM-only, RAG-only, and LLM+RAG modes."""

from __future__ import annotations

from statistics import mean
from typing import Any

from neuromind.evaluation.citations import evaluate_citations
from neuromind.evaluation.factuality import compute_factual_consistency
from neuromind.evaluation.hallucination import analyze_hallucinations
from neuromind.evaluation.qa_eval import score_qa_prediction
from neuromind.inference.engine import NeuroMindEngine
from neuromind.schemas import QAExample


class BenchmarkSuite:
    """Runs identical neurological QA questions across selectable engine modes."""

    def __init__(self, engine: NeuroMindEngine) -> None:
        self.engine = engine

    def run_mode(
        self,
        examples: list[QAExample],
        mode: str = "rag_only",
        top_k: int = 4,
        max_new_tokens: int = 120,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        per_example: list[dict[str, Any]] = []
        for ex in examples:
            res = self.engine.answer(
                query=ex.question,
                mode=mode,
                top_k=top_k,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            qa_scores = score_qa_prediction(res.answer, ex)
            fact = compute_factual_consistency(res.answer, res.passages)
            cite = evaluate_citations(res.answer, res.citations)
            hall = analyze_hallucinations(res.answer, res.passages, res.citations)

            retrieved_ids = {c.doc_id for c in res.citations}
            gold_ids = set(ex.source_doc_ids)
            retrieval_hit = (
                float(bool(retrieved_ids & gold_ids)) if (gold_ids and res.citations) else None
            )

            per_example.append(
                {
                    **qa_scores,
                    "consistency_score": fact["consistency_score"],
                    "citation_precision": cite["citation_precision"],
                    "hallucination_risk": hall["risk_level"],
                    "unsupported_claim_rate": hall["unsupported_claim_rate"],
                    "retrieval_hit_at_k": retrieval_hit,
                    "latency_ms": round(res.latency_ms, 2),
                    "prediction": res.answer,
                }
            )

        hits = [r["retrieval_hit_at_k"] for r in per_example if r["retrieval_hit_at_k"] is not None]
        summary = {
            "mode": mode,
            "model_name": self.engine.active_model_label,
            "num_examples": len(per_example),
            "avg_keyword_recall": round(mean(r["keyword_recall"] for r in per_example), 4) if per_example else 0.0,
            "avg_token_f1": round(mean(r["token_f1"] for r in per_example), 4) if per_example else 0.0,
            "avg_rouge_l": round(mean(r["rouge_l"] for r in per_example), 4) if per_example else 0.0,
            "avg_consistency": round(mean(r["consistency_score"] for r in per_example), 4) if per_example else 0.0,
            "avg_citation_precision": round(mean(r["citation_precision"] for r in per_example), 4) if per_example else 0.0,
            "avg_unsupported_rate": round(mean(r["unsupported_claim_rate"] for r in per_example), 4) if per_example else 0.0,
            "retrieval_hit_rate": round(mean(hits), 4) if hits else None,
            "high_hallucination_count": sum(1 for r in per_example if r["hallucination_risk"] == "high"),
            "avg_latency_ms": round(mean(r["latency_ms"] for r in per_example), 2) if per_example else 0.0,
        }
        return {"summary": summary, "details": per_example}

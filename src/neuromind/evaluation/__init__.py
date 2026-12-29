"""Evaluation metrics: perplexity, medical QA accuracy, factuality, citations, hallucination."""

from neuromind.evaluation.benchmark_suite import BenchmarkSuite
from neuromind.evaluation.citations import evaluate_citations
from neuromind.evaluation.factuality import compute_factual_consistency
from neuromind.evaluation.hallucination import analyze_hallucinations
from neuromind.evaluation.perplexity import compute_dataset_perplexity, compute_sliding_perplexity
from neuromind.evaluation.qa_eval import score_qa_prediction
from neuromind.evaluation.reports import generate_markdown_report

__all__ = [
    "BenchmarkSuite",
    "analyze_hallucinations",
    "compute_dataset_perplexity",
    "compute_factual_consistency",
    "compute_sliding_perplexity",
    "evaluate_citations",
    "generate_markdown_report",
    "score_qa_prediction",
]

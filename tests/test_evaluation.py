from neuromind.data.sources.seed_corpus import load_seed_qa_benchmark
from neuromind.evaluation import (
    analyze_hallucinations,
    compute_factual_consistency,
    compute_sliding_perplexity,
    evaluate_citations,
    score_qa_prediction,
)
from neuromind.model.transformer import NeuroMindLM
from neuromind.schemas import ChunkRecord, Citation, RetrievedPassage


def test_qa_metrics_high_for_good_answer():
    ex = load_seed_qa_benchmark()[0]
    res = score_qa_prediction(ex.reference_answer, ex)
    assert res["token_f1"] == 1.0
    assert res["rouge_l"] == 1.0
    assert res["keyword_recall"] > 0.5


def test_citation_and_hallucination_detection():
    chunk = ChunkRecord(
        chunk_id="c1",
        doc_id="d1",
        chunk_index=0,
        text="Levodopa combined with carbidopa is established symptomatic therapy for Parkinson's disease.",
        title="PD Overview",
        source="seed_corpus",
        evidence_level="established",
    )
    passages = [RetrievedPassage(rank=1, score=0.9, dense_score=0.9, lexical_score=1.0, chunk=chunk)]
    citations = [Citation(index=1, doc_id="d1", title="PD Overview", source="seed_corpus")]

    good_cite = evaluate_citations("Levodopa is established therapy [1].", citations)
    assert good_cite["citation_precision"] == 1.0
    assert good_cite["fabricated_indices"] == []

    bad_hall = analyze_hallucinations(
        "Unicorns are a guaranteed cure for epilepsy [9].",
        passages,
        citations,
    )
    assert bad_hall["risk_level"] == "high"
    assert 9 in bad_hall["fabricated_indices"]

    good_fact = compute_factual_consistency(
        "Levodopa combined with carbidopa is symptomatic therapy for Parkinson's disease.",
        passages,
    )
    assert good_fact["consistency_score"] == 1.0


def test_sliding_perplexity_runs(tiny_model_cfg):
    from neuromind.evaluation.perplexity import compute_bits_per_byte

    model = NeuroMindLM(tiny_model_cfg)
    stats = compute_sliding_perplexity(
        model, list(range(1, 50)), max_length=24, stride=12, total_utf8_bytes=200
    )
    assert stats["tokens"] == 48
    assert stats["perplexity"] > 1.0
    assert stats["bits_per_byte"] > 0.0
    assert compute_bits_per_byte(1.0, 100, 400) > 0.0

"""Tests for Radford et al. (2018) GPT-1 two-stage framework integrated into NeuroMind."""

from __future__ import annotations

import torch

from neuromind.model.config import NeuroMindConfig
from neuromind.model.task_heads import GPT1InputTransformer, NeuroMindForSequenceTask
from neuromind.model.transformer import NeuroMindLM
from neuromind.tokenizer import NeuroTokenizer, train_bpe_tokenizer
from neuromind.training.gpt1_finetuner import GPT1FineTuner
from neuromind.evaluation.zero_shot_gpt1 import zero_shot_acceptability, zero_shot_multiple_choice
from neuromind.utils.io_utils import write_jsonl


def _build_tok(tmp_path, seed_docs):
    jsonl = tmp_path / "train.jsonl"
    write_jsonl((d.to_dict() for d in seed_docs), jsonl)
    tok_dir = tmp_path / "tok"
    train_bpe_tokenizer([jsonl], tok_dir, vocab_size=400, min_frequency=1)
    return NeuroTokenizer.load(tok_dir), tok_dir


def test_gpt1_joint_objective_and_all_four_task_heads(tmp_path, seed_docs):
    tok, _ = _build_tok(tmp_path, seed_docs)
    cfg = NeuroMindConfig(
        name="gpt1_tiny",
        vocab_size=tok.vocab_size,
        max_seq_len=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=4,
        d_model=64,
        d_ff=128,
        pos_encoding="learned",
        norm_type="layernorm",
        ffn_type="gelu",
        dropout=0.0,
        attention_dropout=0.0,
    )
    tx = GPT1InputTransformer(tok, max_seq_len=48)

    # 1. Classification + Eq. 5 joint loss check: L_3 = L_2 + lambda * L_1
    backbone = NeuroMindLM(cfg)
    clf = NeuroMindForSequenceTask(backbone, num_labels=3, task_type="classification", aux_lm_lambda=0.5)
    ids, pos, lm_l = tx.pad_batch([tx.encode_classification("Alzheimer amyloid plaques")])
    out = clf(ids, pos, labels=torch.tensor([1]), lm_labels=lm_l)
    expected = out["task_loss"] + 0.5 * out["aux_lm_loss"]
    assert torch.allclose(out["loss"], expected, atol=1e-5)

    # 2. Entailment
    ent = NeuroMindForSequenceTask(NeuroMindLM(cfg), num_labels=2, task_type="entailment", aux_lm_lambda=0.5)
    e_ids, e_pos, e_lm = tx.pad_batch([tx.encode_entailment("Stroke cuts blood flow.", "CT excludes bleed.")])
    e_out = ent(e_ids, e_pos, labels=torch.tensor([0]), lm_labels=e_lm)
    assert e_out["logits"].shape == (1, 2)

    # 3. Dual-order Similarity (symmetric element-wise sum)
    sim = NeuroMindForSequenceTask(NeuroMindLM(cfg), num_labels=2, task_type="similarity", aux_lm_lambda=0.5)
    f_pair, r_pair = tx.encode_similarity_pair("Parkinson tremor", "Levodopa dopamine")
    f_ids, f_pos, f_lm = tx.pad_batch([f_pair])
    r_ids, r_pos, r_lm = tx.pad_batch([r_pair])
    s_out = sim(f_ids, f_pos, labels=torch.tensor([1]), lm_labels=f_lm, input_ids_rev=r_ids, extract_pos_rev=r_pos, lm_labels_rev=r_lm)
    assert s_out["logits"].shape == (1, 2)

    # 4. Multiple-Choice QA (softmax across K choices)
    mc = NeuroMindForSequenceTask(NeuroMindLM(cfg), num_labels=3, task_type="multiple_choice", aux_lm_lambda=0.5)
    c_items = tx.encode_multiple_choice("HTT CAG repeat.", "Which disease?", ["Huntington", "Stroke", "ALS"])
    c_ids, c_pos, c_lm = tx.pad_batch(c_items)
    t_len = c_ids.size(1)
    mc_out = mc(c_ids.view(1, 3, t_len), c_pos.view(1, 3), labels=torch.tensor([0]), lm_labels=c_lm.view(1, 3, t_len))
    assert mc_out["logits"].shape == (1, 3)


def test_partial_layer_transfer_and_zero_shot_probes(tmp_path, seed_docs):
    tok, tok_dir = _build_tok(tmp_path, seed_docs)
    cfg = NeuroMindConfig(
        name="gpt1_xfer",
        vocab_size=tok.vocab_size,
        max_seq_len=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=4,
        d_model=64,
        d_ff=128,
        pos_encoding="learned",
        norm_type="layernorm",
        ffn_type="gelu",
        dropout=0.0,
        attention_dropout=0.0,
    )
    src = NeuroMindLM(cfg)
    dst = NeuroMindLM(cfg)
    info = dst.load_partial_pretrained(src.state_dict(), num_layers_to_transfer=2)
    assert info["layers_transferred"] == 2
    assert torch.equal(src.blocks[1].attn.q_proj.weight, dst.blocks[1].attn.q_proj.weight)
    assert not torch.equal(src.blocks[3].attn.q_proj.weight, dst.blocks[3].attn.q_proj.weight)

    # Zero-shot probes run cleanly
    zs1 = zero_shot_multiple_choice(
        src, tok,
        [{"context": "Stroke.", "question": "Disease?", "choices": ["Stroke", "Epilepsy"], "answer_index": 0}],
    )
    assert zs1["num_items"] == 1
    zs2 = zero_shot_acceptability(src, tok, [("Parkinson's disease.", "Banana rocket.")])
    assert zs2["num_pairs"] == 1

    # Stage 2 fine-tuner end-to-end smoke
    tuner = GPT1FineTuner(
        {
            "task": "entailment",
            "tokenizer_dir": str(tok_dir),
            "max_seq_len": 48,
            "batch_size": 2,
            "epochs": 1,
            "learning_rate": 1e-3,
            "aux_lm_lambda": 0.5,
            "output_dir": str(tmp_path / "gpt1_out"),
            "log_dir": str(tmp_path / "logs"),
            "device": "cpu",
        },
        model_cfg=cfg,
    )
    summary = tuner.train(train_docs=seed_docs[:6], val_docs=seed_docs[6:8], use_pretrained=False)
    assert summary["train_examples"] > 0
    assert 0.0 <= summary["train_acc"] <= 1.0


def test_gpt1_review_regression_fixes(tmp_path, seed_docs):
    import pytest
    from neuromind.training.gpt1_finetuner import (
        build_disease_classification_examples,
        build_entailment_examples,
        build_similarity_examples,
    )

    _, tok_dir = _build_tok(tmp_path, seed_docs)

    # Bug 5: missing pretrained checkpoint MUST raise FileNotFoundError (no silent random fallback)
    tuner = GPT1FineTuner(
        {
            "task": "classification",
            "tokenizer_dir": str(tok_dir),
            "pretrained_checkpoint": str(tmp_path / "does_not_exist.pt"),
            "device": "cpu",
        }
    )
    with pytest.raises(FileNotFoundError):
        tuner.train(train_docs=seed_docs, val_docs=[], use_pretrained=True)

    # Label leakage fix: disease names masked in classification input
    clf_ex, _ = build_disease_classification_examples(seed_docs, mask_diseases=True)
    assert clf_ex
    assert "[DISEASE]" in clf_ex[0].text_a

    # Bug 3: bounded similarity sampling even on larger replicated corpus
    many_docs = []
    for i in range(60):
        base = seed_docs[i % len(seed_docs)]
        many_docs.append(type(base)(**{**base.to_dict(), "doc_id": f"d_{i}"}))
    sim_ex, _ = build_similarity_examples(many_docs, seed=42, max_pairs=100)
    assert len(sim_ex) == 100

    # Bug 4: fast same-disease / perturbed hard negatives
    ent_ex, _ = build_entailment_examples(many_docs, seed=42, max_examples=60)
    assert len(ent_ex) == 60
    assert {e.label for e in ent_ex} == {0, 1}

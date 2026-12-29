import torch

from neuromind.model.config import NeuroMindConfig
from neuromind.model.generation import generate_tokens
from neuromind.model.transformer import NeuroMindLM


def test_forward_shapes_and_weight_tying(tiny_model_cfg):
    model = NeuroMindLM(tiny_model_cfg)
    assert model.lm_head.weight is model.token_emb.weight
    x = torch.randint(0, tiny_model_cfg.vocab_size, (2, 16))
    y = torch.randint(0, tiny_model_cfg.vocab_size, (2, 16))
    out = model(x, labels=y)
    assert out["logits"].shape == (2, 16, tiny_model_cfg.vocab_size)
    assert out["loss"] is not None and out["loss"].item() > 0


def test_strict_causality_no_future_leakage(tiny_model_cfg):
    model = NeuroMindLM(tiny_model_cfg)
    model.eval()
    x1 = torch.randint(0, tiny_model_cfg.vocab_size, (1, 12))
    x2 = x1.clone()
    x2[0, 6:] = (x2[0, 6:] + 7) % tiny_model_cfg.vocab_size

    with torch.no_grad():
        logits1 = model(x1)["logits"]
        logits2 = model(x2)["logits"]

    # Positions 0..5 must be completely unaffected by edits at positions >= 6
    assert torch.allclose(logits1[:, :6, :], logits2[:, :6, :], atol=1e-5)
    assert not torch.allclose(logits1[:, 6:, :], logits2[:, 6:, :], atol=1e-5)


def test_kv_cache_matches_full_forward(tiny_model_cfg):
    model = NeuroMindLM(tiny_model_cfg)
    model.eval()
    x = torch.randint(0, tiny_model_cfg.vocab_size, (1, 10))
    with torch.no_grad():
        full_logits = model(x, use_cache=False)["logits"]
        prefill = model(x[:, :7], use_cache=True)
        past = prefill["past_key_values"]
        for t in range(7, 10):
            step = model(x[:, t : t + 1], past_key_values=past, use_cache=True)
            past = step["past_key_values"]
            assert torch.allclose(step["logits"][:, -1, :], full_logits[:, t, :], atol=1e-4)


def test_learned_pos_and_layernorm_gelu_variant():
    cfg = NeuroMindConfig(
        name="classic_gpt",
        vocab_size=128,
        max_seq_len=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=4,
        d_model=64,
        d_ff=256,
        pos_encoding="learned",
        norm_type="layernorm",
        ffn_type="gelu",
        use_sdpa=False,
        dropout=0.0,
        attention_dropout=0.0,
    )
    model = NeuroMindLM(cfg)
    x = torch.randint(0, 128, (2, 10))
    out = model(x, labels=x)
    assert out["logits"].shape == (2, 10, 128)
    gen = generate_tokens(model, x[:1, :4], max_new_tokens=5, temperature=0.0)
    assert gen.shape == (1, 9)

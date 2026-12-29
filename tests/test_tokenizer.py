from neuromind.tokenizer import NeuroTokenizer, analyze_tokenizer, train_bpe_tokenizer
from neuromind.tokenizer.pretokenize import pretokenize_jsonl_to_bin
from neuromind.utils.io_utils import write_jsonl


def test_bpe_train_roundtrip_and_pretokenize(tmp_path, seed_docs):
    jsonl = tmp_path / "train.jsonl"
    write_jsonl((d.to_dict() for d in seed_docs), jsonl)

    tok_dir = tmp_path / "tok"
    train_bpe_tokenizer([jsonl], tok_dir, vocab_size=512, min_frequency=1)
    tok = NeuroTokenizer.load(tok_dir)
    assert tok.vocab_size > 100

    sample = "Parkinson's disease involves alpha-synuclein and levodopa therapy."
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    decoded = tok.decode(ids, skip_special_tokens=True)
    assert "Parkinson" in decoded
    assert "levodopa" in decoded

    stats = analyze_tokenizer(tok, sample_texts=[sample])
    assert stats["avg_tokens_per_neuro_term"] >= 1.0

    bin_path = tmp_path / "train.bin"
    meta = pretokenize_jsonl_to_bin(jsonl, bin_path, tok)
    assert bin_path.exists()
    assert meta["num_tokens"] > 100

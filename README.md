# NeuroMind — Domain-Specific Neurological Language Model

An experimental, modular research repository implementing a custom decoder-only Transformer LLM from scratch in PyTorch, LoRA domain adaptation for pretrained biomedical models (`BioGPT` / `GPT-2`), a decoupled FAISS + BM25 RAG retrieval system, and a multi-metric evaluation suite — engineered for a laptop with **NVIDIA GeForce MX550 (2 GiB VRAM)** and **Intel Core i5-1335U**.

> **Medical Disclaimer:** NeuroMind is strictly an educational and experimental research prototype. It is **not** a medical device, has **not** been clinically validated, and must **not** be used for diagnosis or treatment decisions.

## Hardware Audit & Parameter Sizing

| Component | Detected Specification |
|---|---|
| CPU | 13th Gen Intel Core i5-1335U (10 cores / 12 threads) |
| GPU | NVIDIA GeForce MX550 (2,048 MiB VRAM, Turing CC 7.5, FP16 supported, no BF16/Tensor Cores) |
| RAM | 15.68 GiB total |
| Python | 3.12 (`.venv` recommended) |

| Config | Approx. Params | Purpose |
|---|---|---|
| `configs/model/neuromind_micro.yaml` | ~5.3M | Fast CPU/GPU smoke test & unit debugging |
| `configs/model/neuromind_small.yaml` | ~14.0M | Primary MX550 from-scratch model |
| `configs/model/neuromind_medium.yaml` | ~29.6M | Stretch MX550 ceiling (grad ckpt + FP16 AMP) |
| `configs/model/neuromind_hybrid_50m.yaml` | ~49.3M | Reference GQA hybrid config |

## Architecture Overview

```text
configs/
  model/        micro, small, medium, hybrid_50m YAML configs
  training/     scratch_smoke, scratch_small, scratch_medium, lora_biogpt, lora_gpt2
  data/         diseases.yaml (8 neurological diseases + MeSH), sources.yaml
  rag/          default_rag.yaml (CPU embeddings, FAISS, hybrid BM25 RRF)
  eval/         default_eval.yaml
src/neuromind/
  utils/        hardware audit, memory guard, atomic checkpoints, logging, seeding
  data/
    sources/    PubMed E-utilities, PMC OA, MedlinePlus, local PDFs, offline seed corpus
    preprocessing/ cleaning, dedup (SHA256+Jaccard), disease/evidence tagging, quality filter
    builders/   corpus builder, stratified split builder, QA benchmark builder
    dataset.py  memory-mapped BinaryTokenDataset
  tokenizer/    custom Byte-Level BPE trainer, wrapper, medical fertility analysis, .bin shards
  model/        RMSNorm/LayerNorm, RoPE/Learned PosEmb, MHA/GQA+SDPA+KV-cache, GELU/SwiGLU,
                Pre-Norm TransformerBlock, NeuroMindLM, autoregressive generation, HF adapter
  training/     WarmupCosineScheduler, AdamW weight-decay groups, callbacks,
                ScratchTrainer (AMP + grad accum + resume + OOM guard), LoRATrainer (PEFT)
  rag/          loaders, section-aware chunker, embeddings (ST + offline TF-IDF SVD fallback),
                FAISS store, BM25 + RRF reranker, NeuroRetriever, grounding, RAGPipeline
  evaluation/   perplexity, QA metrics (keyword/F1/ROUGE-L), factual consistency,
                citation precision, hallucination risk analyzer, benchmark suite, reports
  inference/    unified NeuroMindEngine (llm_only / rag_only / llm_plus_rag), safety checks
scripts/        01_audit_hardware.py .. 10_generate.py
tests/          comprehensive unit & smoke test suite
```

## Setup

Activate `.venv` and optionally install CUDA-enabled PyTorch (for MX550 acceleration) and `peft`:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -e . --no-deps
pip install peft
# To enable NVIDIA MX550 CUDA acceleration (replaces CPU-only torch):
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
```

## End-to-End CLI Workflow

```powershell
python scripts/01_audit_hardware.py
python scripts/02_fetch_corpus.py --max-per-disease 100   # add --seed-only for offline test
python scripts/03_build_corpus.py
python scripts/04_train_tokenizer.py --vocab-size 8192
python scripts/05_prepare_tokens.py
python scripts/06_train_scratch.py --config configs/training/scratch_smoke.yaml
python scripts/08_build_rag_index.py
python scripts/09_evaluate.py --checkpoint checkpoints/scratch/smoke/latest.pt
python scripts/10_generate.py --mode llm_plus_rag --checkpoint checkpoints/scratch/smoke/latest.pt --query "What causes Parkinson's disease?"
```

### Approach 2: Pretrained Biomedical LoRA Fine-Tuning
```powershell
python scripts/07_train_lora.py --config configs/training/lora_biogpt.yaml
python scripts/10_generate.py --mode llm_plus_rag --hf-model microsoft/biogpt --lora-dir checkpoints/lora/biogpt/adapter --query "Compare established treatments for ischemic stroke."
```

### GPT-1 Two-Stage Research Extensions (Radford et al., 2018)
Implements the core ideas of *Improving Language Understanding by Generative Pre-Training*:
- **Paper-faithful preset:** `configs/model/neuromind_gpt1_mini.yaml` (learned positional embeddings, LayerNorm, GELU, `dropout=0.1`, $N(0,0.02)$ init)
- **Stage 2 joint objective (Eq. 5):** $L_3(\mathcal{C}) = L_2(\mathcal{C}) + \lambda L_1(\mathcal{C})$ with $\lambda = 0.5$, `lr = 6.25e-5`, `weight_decay = 0.01`, warmup `0.2%` (`src/neuromind/model/task_heads.py`, `src/neuromind/training/gpt1_finetuner.py`)
- **Traversal-style input transformations (Fig. 1 right):** `classification` (8 diseases), `evidence` (established vs emerging), `entailment` (claim vs PubMed premise), `similarity` (dual-order symmetric sum), and `multiple_choice` (softmax over answer candidates)
- **Zero-shot probes (Section 5, Fig. 2 right):** `src/neuromind/evaluation/zero_shot_gpt1.py` (avg token log-prob MCQA, acceptability ranking, restricted-vocabulary polarity)
- **Partial layer transfer (Fig. 2 left) & Table 5 ablations:**

```powershell
python scripts/11_finetune_gpt1_task.py --config configs/training/gpt1_finetune.yaml --task entailment
python scripts/12_gpt1_ablations.py --config configs/training/gpt1_finetune.yaml --task entailment
```

## Running Tests
```powershell
pytest
```

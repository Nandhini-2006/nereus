# Nereus — Domain-Specific Neurological Language Model

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Status: Research Prototype](https://img.shields.io/badge/Status-Experimental%20Research-orange)]()

> **Medical & Scientific Disclaimer:** **Nereus (NeuroMind)** is an experimental, open-source research and educational framework for exploring domain-specific neurological language modeling. It is **not** a medical device, has **not** undergone independent clinical validation, and must **not** be used for diagnosis, treatment planning, clinical decision-making, or medical emergencies. Always consult a qualified neurologist or licensed healthcare professional.

---

## Table of Contents

1. [Overview](#overview)
2. [System Architecture](#system-architecture)
3. [Hardware Audit & Memory Budget](#hardware-audit--memory-budget)
4. [Model Architecture & Variants](#model-architecture--variants)
5. [GPT-1 Two-Stage Research Extensions](#gpt-1-two-stage-research-extensions)
6. [Neurological Knowledge Domain & 150k Data Pipeline](#neurological-knowledge-domain--150k-data-pipeline)
7. [Custom Tokenization & Binary Shards](#custom-tokenization--binary-shards)
8. [Training Strategies](#training-strategies)
9. [Decoupled RAG Subsystem](#decoupled-rag-subsystem)
10. [Evaluation & Hallucination Analysis](#evaluation--hallucination-analysis)
11. [Project Structure](#project-structure)
12. [Installation & Setup](#installation--setup)
13. [End-to-End CLI Walkthrough](#end-to-end-cli-walkthrough)
14. [Verified Smoke-Test Results](#verified-smoke-test-results)
15. [Testing](#testing)
16. [Limitations & Roadmap](#limitations--roadmap)
17. [References & License](#references--license)

---

## Overview

**Nereus (NeuroMind)** implements a complete, modular, locally executable neurological LLM stack built from first principles in PyTorch — designed to run within the strict memory envelope of a consumer laptop (**NVIDIA GeForce MX550, 2 GiB VRAM** and **Intel Core i5-1335U**), with zero reliance on paid APIs or cloud GPUs.

### Key Capabilities
- **Decoder-Only Transformer from Scratch:** Clean PyTorch implementations of RMSNorm/LayerNorm, Rotary Position Embeddings (RoPE) & learned absolute embeddings, Multi-Head & Grouped-Query Attention (MHA/GQA) with SDPA and KV caching, GELU/SwiGLU FFNs, pre-norm residual blocks, weight tying, and gradient checkpointing.
- **GPT-1 (Radford et al., 2018) Two-Stage Framework:** Full implementation of unsupervised generative pre-training followed by discriminative fine-tuning with an auxiliary language modeling objective ($L_3 = L_2 + \lambda L_1$), traversal-style input transformations for 4 downstream neurological tasks, partial layer-transfer ablations, and zero-shot heuristic probes.
- **Scalable Literature Pipeline (Up to 150,000+ Documents):** Streaming, resumable NCBI PubMed, PubMed Central (PMC) Open Access, MedlinePlus, and local PDF ingestion across **8 core neurological diseases**, with compact MinHash deduplication and heuristic evidence-tier tagging (*established consensus* vs. *emerging/preclinical research*).
- **Parameter-Efficient Biomedical Adaptation:** PEFT **LoRA** fine-tuning (with optional 4-bit/8-bit QLoRA hooks) for pretrained models such as `microsoft/biogpt` (347M) and `gpt2` (124M).
- **Strictly Decoupled RAG Engine:** CPU-friendly embeddings (`sentence-transformers` with offline TF-IDF+SVD fallback), FAISS (`IndexFlatIP` / `IndexIVFFlat`), pure-Python BM25 Okapi + Reciprocal Rank Fusion (RRF), disease/evidence metadata filtering, and inline source attribution.
- **Multi-Metric Evaluation Suite:** Perplexity, keyword recall, token F1, ROUGE-L, claim-level factual consistency, fabricated citation detection, overconfident medical wording detection, and automated Markdown/JSON comparative reports.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Data["Data & Provenance Pipeline"]
        S1["PubMed E-utilities"] --> RAW["Streaming JSONL + Resume State"]
        S2["PMC Open Access"] --> RAW
        S3["MedlinePlus / Local PDFs"] --> RAW
        RAW --> PREP["Clean + Filter + Fast MinHash Dedup"]
        PREP --> TAG["Multi-Label Disease & Evidence-Tier Tagging"]
        TAG --> SPLIT["Stratified Train / Val / Test Splits"]
    end

    subgraph LLM["Core LLM (Two-Stage + LoRA)"]
        SPLIT --> BPE["Streaming Byte-Level BPE Tokenizer"]
        BPE --> BIN["Memory-Mapped .bin Shards"]
        BIN --> S1PT["Stage 1: Causal LM Pre-Training (NeuroMindLM)"]
        S1PT --> S2FT["Stage 2: GPT-1 Discriminative Fine-Tuning (Eq. 5)"]
        S1PT --> ZS["Zero-Shot Heuristic Probes (Sec. 5)"]
        SPLIT --> LORA["Approach 2: Pretrained BioGPT / GPT-2 + LoRA"]
    end

    subgraph RAG["Decoupled RAG Subsystem (CPU)"]
        TAG --> CHUNK["Section-Aware Sliding Chunker"]
        CHUNK --> EMB["Dense Embedder (ST / TF-IDF+SVD)"]
        EMB --> FAISS["FAISS Index + BM25 Hybrid RRF"]
    end

    S1PT --> ENGINE["Unified Inference Engine (llm_only / rag_only / llm_plus_rag)"]
    LORA --> ENGINE
    FAISS --> ENGINE
    ENGINE --> EVAL["Evaluation: PPL, QA, Factuality, Citations, Hallucination"]
```

---

## Hardware Audit & Memory Budget

The architecture and training recipes are grounded in a measured audit of the target laptop:

| Component | Detected Specification | Engineering Impact |
|---|---|---|
| **OS** | Windows 11 (build 26320) | PowerShell CLI scripts; Python 3.12 recommended |
| **CPU** | 13th Gen Intel Core i5-1335U (10 cores / 12 threads) | Runs data prep, BPE, FAISS, and embeddings cleanly on CPU |
| **GPU** | NVIDIA GeForce MX550 (Turing TU117, **CC 7.5**) | **FP16 supported**; no native BF16 or Tensor Cores |
| **VRAM** | **2,048 MiB (2.0 GiB)** total (~1.9 GiB free) | ~320 MiB CUDA overhead leaves ~1.5 GiB usable VRAM |
| **System RAM** | 15.68 GiB total | Close background apps before large training runs |
| **Disk** | ~89–94 GiB free | Plenty of space for 150k corpus + `.bin` shards + checkpoints |

### Why 100M–350M From-Scratch Training Is Avoided on 2 GiB VRAM
With standard AdamW training, static parameter memory is approximately:

$$\text{Static Training Memory} \approx 16\text{ bytes/param} \quad (\text{FP32 weights } 4 + \text{grads } 4 + \text{Adam } m,v\ 8)$$

| Model Size | Weights (FP32 / FP16) | Weights + Grads + AdamW | Est. Total VRAM (incl. ctx & act.) | Feasible on MX550 (2 GiB)? |
|---|---|---|---|---|
| **~6.3M** (`micro`) | 25 MB / 13 MB | ~96 MB | ~0.50 GiB | Yes (fast sanity tests) |
| **~13.8M** (`small`) | 55 MB / 28 MB | ~210 MB | ~0.8–1.0 GiB | **Yes (recommended target)** |
| **~29.4M** (`medium`) | 118 MB / 59 MB | ~448 MB | ~0.9–1.3 GiB | Yes (`grad_ckpt=True`, `bs=2`) |
| **~43.6M** (`hybrid_50m`) | 174 MB / 87 MB | ~665 MB | ~1.1–1.6 GiB | Borderline / hybrid reference |
| **100M** | 400 MB / 200 MB | ~1,600 MB | **> 2.1 GiB** | **No (OOM on MX550)** |
| **350M** | 1,400 MB / 700 MB | ~5,600 MB | **> 6.2 GiB** | **No (OOM full; feasible w/ LoRA)** |

> **Key insight:** Full-parameter training stays in the **6M–29M** range, while **LoRA domain adaptation** lets us adapt pretrained **124M–347M** models (`gpt2`, `microsoft/biogpt`) inside the same VRAM envelope because optimizer states are only maintained for the small adapter matrices.

---

## Model Architecture & Variants

All custom models share a single configurable implementation (`src/neuromind/model/transformer.py`):

| Config File | Params | Layers | Hidden (`d_model`) | Heads / KV | FFN | Pos Encoding | Norm | Grad Ckpt |
|---|---|---|---|---|---|---|---|---|
| [neuromind_micro.yaml](configs/model/neuromind_micro.yaml) | **6.29M** | 4 | 256 | 4 / 4 | SwiGLU (1024) | RoPE | RMSNorm | `false` |
| [neuromind_small.yaml](configs/model/neuromind_small.yaml) | **13.77M** | 6 | 384 | 6 / 6 | GELU (1536) | RoPE | RMSNorm | `false` |
| [neuromind_gpt1_mini.yaml](configs/model/neuromind_gpt1_mini.yaml) | **~14.0M** | 6 | 384 | 6 / 6 | GELU (1536) | Learned | LayerNorm | `false` |
| [neuromind_medium.yaml](configs/model/neuromind_medium.yaml) | **29.37M** | 8 | 512 | 8 / 8 | GELU (2048) | RoPE | RMSNorm | `true` |
| [neuromind_hybrid_50m.yaml](configs/model/neuromind_hybrid_50m.yaml) | **43.59M** | 10 | 576 | 8 / 4 (GQA) | SwiGLU (1536) | RoPE | RMSNorm | `true` |

- **Exact parameter counts:** Analytically computed in `NeuroMindConfig.estimate_params()` and checked against `model.count_parameters()` in tests (assuming `vocab_size=8192`, except `hybrid_50m` at `12288`).

### Implemented Transformer Primitives
- **Normalization (`norms.py`):** From-scratch `RMSNorm` and `LayerNorm` (computed in FP32 for numerical stability).
- **Position Encodings (`embeddings.py`):** Rotary Position Embeddings (**RoPE**) with dynamic cache expansion, plus GPT-1-style learned absolute positional embeddings.
- **Causal Self-Attention (`attention.py`):** Standard MHA and Grouped-Query Attention (GQA), PyTorch `scaled_dot_product_attention` (SDPA) with explicit causal-mask fallback, and autoregressive **KV caching** (verified numerically equivalent to full forward passes).
- **Feed-Forward Networks (`ffn.py`):** Standard GELU MLP (approximate tanh) and gated **SwiGLU** FFN.
- **Residual Block & Weight Init (`block.py`, `transformer.py`):** Pre-norm residual connections, tied token embedding / LM-head weights, $N(0, 0.02)$ initialization, and GPT-2-style $1/\sqrt{2L}$ scaling on residual output projections.
- **Decoding (`generation.py`):** Greedy, temperature, top-$k$, top-$p$ (nucleus), repetition penalty, EOS early stopping, and sliding-window context management.

---

## GPT-1 Two-Stage Research Extensions

Nereus incorporates the core framework from **Radford, Narasimhan, Salimans, & Sutskever (2018)**, *Improving Language Understanding by Generative Pre-Training*:

### 1. Stage 1 — Unsupervised Generative Pre-Training (Eq. 1–2)
Over an unlabeled neurological corpus $\mathcal{U} = \{u_1, \dots, u_n\}$ with context window $k$:

$$L_1(\mathcal{U}) = \sum_i \log P(u_i \mid u_{i-k}, \dots, u_{i-1}; \Theta)$$

### 2. Stage 2 — Discriminative Fine-Tuning with Auxiliary LM Loss (Eq. 3–5)
Implemented in `src/neuromind/model/task_heads.py` (`NeuroMindForSequenceTask`) and `src/neuromind/training/gpt1_finetuner.py` (`GPT1FineTuner`). Only a single linear matrix $W_y$ is added over the final hidden state $h_l^m$ at the `<e>` extract token:

$$P(y \mid x^1, \dots, x^m) = \text{softmax}(h_l^m W_y)$$

$$L_2(\mathcal{C}) = \sum_{(x, y)} \log P(y \mid x^1, \dots, x^m)$$

$$L_3(\mathcal{C}) = L_2(\mathcal{C}) + \lambda \cdot L_1(\mathcal{C})$$

Default Stage 2 hyperparameters in [gpt1_finetune.yaml](configs/training/gpt1_finetune.yaml) follow Section 4.1 of the paper: `aux_lm_lambda = 0.5`, `learning_rate = 6.25e-5`, `weight_decay = 0.01`, `warmup_ratio = 0.002`, `classifier_dropout = 0.1`, `epochs = 3`.

### 3. Traversal-Style Input Transformations (Section 3.3, Fig. 1 Right)
All structured neurological tasks are converted into contiguous token sequences (`GPT1InputTransformer`):

| Task | Input Sequence Format | Neurological Application |
|---|---|---|
| `classification` | `[<s>, passage, <e>]` | 8-class neurological disease classification |
| `evidence` | `[<s>, passage, <e>]` | Evidence-tier classification (*established* vs. *emerging* vs. *preclinical*) |
| `entailment` | `[<s>, premise, <$>, hypothesis, <e>]` | Claim verification against retrieved literature (*entailed* / *contradicted*) |
| `similarity` | `[<s>, t1, <$>, t2, <e>]` + `[<s>, t2, <$>, t1, <e>]` | Symmetric element-wise sum of both orderings before $W_y$ |
| `multiple_choice` | `[<s>, context, question, <$>, choice_k, <e>]` | Softmax scoring across candidate neurological answers |

### 4. Partial Layer Transfer & Table 5 Ablations
- `NeuroMindLM.load_partial_pretrained(state_dict, num_layers_to_transfer=k)` reproduces **Figure 2 (left)** by transferring embeddings plus only the first $k \in [0, L]$ Transformer blocks.
- `scripts/12_gpt1_ablations.py` automatically runs the **3 Table 5 ablations** (full with $\lambda=0.5$, without auxiliary LM $\lambda=0$, and without pre-training from random initialization), the layer-transfer curve, and zero-shot probes.

### 5. Zero-Shot Heuristic Probes (Section 5, Fig. 2 Right)
Implemented in `src/neuromind/evaluation/zero_shot_gpt1.py` to evaluate a **purely pre-trained** model without any supervised fine-tuning:
- **Multiple-Choice Ranking:** Selects the candidate with highest average conditional token log-probability (RACE-style).
- **Acceptability Ranking:** Scores valid neurological statements against corrupted/implausible variants (CoLA-style).
- **Restricted-Vocabulary Polarity Probe:** Compares next-token probability over two target concepts (SST-2-style).

---

## Neurological Knowledge Domain & 150k Data Pipeline

### Covered Diseases (`configs/data/diseases.yaml`)
1. **Alzheimer's disease** (`amyloid-beta`, `tauopathy`, neurofibrillary tangles, hippocampus)
2. **Parkinson's disease** (`alpha-synuclein`, Lewy bodies, substantia nigra, levodopa, bradykinesia)
3. **Epilepsy** (focal/generalized seizures, `status epilepticus`, drug-resistant epilepsy, EEG, ASMs)
4. **Multiple sclerosis** (demyelination, RRMS/SPMS/PPMS, McDonald criteria, oligoclonal bands, DMTs)
5. **Dementia** (vascular, frontotemporal, Lewy body dementia, mild cognitive impairment)
6. **Amyotrophic lateral sclerosis (ALS)** (motor neuron disease, `TDP-43`, `C9orf72`, `SOD1`, riluzole, tofersen)
7. **Huntington's disease** (`HTT` gene, CAG repeat, chorea, striatal atrophy, VMAT2 inhibitors)
8. **Stroke & cerebrovascular disorders** (ischemic, hemorrhagic, TIA, subarachnoid hemorrhage, thrombolysis, thrombectomy)

### Reputable Sources & Evidence Attribution
| Source | Module | License / Attribution |
|---|---|---|
| **PubMed E-utilities** | `src/neuromind/data/sources/pubmed.py` | Abstract metadata, PMID, DOI, journal, year, MeSH, pub types |
| **PubMed Central (PMC) OA** | `src/neuromind/data/sources/pmc.py` | Open-access full texts (supports `pmc`, `pmcid`, `pmc-uid` XML IDs) |
| **MedlinePlus (NIH/NLM)** | `src/neuromind/data/sources/medlineplus.py` | Public-domain patient & clinical overviews |
| **Local PDFs / TXT / MD** | `src/neuromind/data/sources/local_pdf.py` | Extracted via PyMuPDF (`fitz`) |
| **Curated Seed Corpus** | `src/neuromind/data/sources/seed_corpus.py` | 10 concise starter records (offline smoke tests only) |

Every document is tagged by `evidence_tagging.py` into one of five tiers (`established`, `moderate_clinical`, `emerging_research`, `preclinical`, `uncertain`) so established clinical guidance is explicitly separated from preliminary or animal-model research.

### High-Scale Fetch Profiles (`configs/data/sources.yaml`)
| Profile | PubMed / Disease | PMC OA / Disease | MedlinePlus / Disease | Total Ceiling |
|---|---:|---:|---:|---:|
| `smoke` | — | — | — | **10** (offline seed) |
| `starter` | 500 | 50 | 20 | **~4,560** |
| `standard` | 2,000 | 200 | 35 | **~18,000** |
| `large` | 5,000 | 500 | 50 | **~44,400** |
| `xlarge` | 10,000 | 1,000 | 50 | **~88,400** |
| **`150k` (default)** | **18,000** | **700** | **50** | **150,000 (1.5 lakh)** |

### Low-RAM & Crash-Safe Engineering
- **Streaming fetch with `--resume`:** Appends HTTP batches straight to JSONL in O(1) RAM and persists `.progress.json` after each disease.
- **NCBI 9,999-cap bypass:** Automatically slices PubMed queries into 4-year windows (`1990–2026`).
- **Fast C-speed MinHash deduplication (`deduplication.py`):** Exact ID/SHA-256 checks followed by 32-bit `zlib.crc32` sampled MinHash + 4-band LSH buckets (**~30 MB RAM for 150k docs**).

> **Note on Repository Data:** Because GitHub rejects files >100 MB, large downloaded corpora (`data/raw/*.jsonl`), binary shards (`data/tokenized/*.bin`), and checkpoints are excluded via `.gitignore`. Only the compact benchmark (`data/benchmarks/neuro_qa.jsonl`) and metadata are tracked in git. Any user can reproduce the full dataset locally with `scripts/02_fetch_corpus.py --profile 150k`.

---

## Custom Tokenization & Binary Shards

- **Byte-Level BPE Trainer (`bpe_trainer.py`):** Streams text lazily directly from JSONL into Hugging Face `tokenizers` (constant RAM even on 150k+ documents).
- **Special Tokens (`constants.py`):** `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|unk|>`, `<|sep|>`, `<|doc|>`, `<|/doc|>`, `<|question|>`, `<|answer|>`, `<|context|>`.
- **Medical Fertility Analysis (`analysis.py`):** Tracks token-per-word fertility and subword fragmentation across 20 neurological terms (e.g., *hyperphosphorylated tau*, *alpha-synuclein*, *status epilepticus*, *tenecteplase*).
- **Streaming Binary Pretokenizer (`pretokenize.py`):** Encodes documents directly into flat `uint16`/`uint32` memory-mapped `.bin` shards (flushed every `250,000` tokens, `< 50 MB RAM`).

---

## Training Strategies

### Approach 1: Training From Scratch (`scratch_trainer.py`)
- Mixed precision (`fp16` AMP + `GradScaler` on Turing CUDA; automatic `fp32` fallback on CPU)
- Gradient accumulation & gradient norm clipping
- Separate AdamW weight-decay parameter groups (decays 2D+ matrices only; skips norms/biases) with optional fused CUDA kernel
- Linear warmup + cosine decay LR schedule (`WarmupCosineScheduler`)
- Atomic checkpoint saving (`latest.pt`, `best.pt`, rotating `step_*.pt`) with full optimizer, scheduler, and scaler resume
- OOM guard with automatic recovery recommendation (halving micro-batch, doubling grad accum, enabling checkpointing)
- Live JSONL & CSV metrics logging (`train_loss`, `ppl`, `lr`, `grad_norm`, `tok/s`, RAM/VRAM snapshots)

### Approach 2: Pretrained Biomedical LoRA Adaptation (`lora_trainer.py`)
- Targets `microsoft/biogpt` (347M) and `gpt2` (124M) via Hugging Face `transformers` + `peft`
- FP16 + gradient checkpointing keeps BioGPT within low-VRAM envelopes
- Optional `load_in_4bit` / `load_in_8bit` (`bitsandbytes`) hooks for QLoRA experiments once CUDA is verified

---

## Decoupled RAG Subsystem

The RAG stack (`src/neuromind/rag/`) is **strictly decoupled** from the core language models so retrieval-only, LLM-only, and LLM+RAG contributions can be evaluated independently:

- **Loaders (`loaders.py`):** Combines processed JSONL literature with local PDFs/TXT/MD papers.
- **Section-Aware Chunker (`chunking.py`):** Preserves section headings, PMIDs, URLs, years, disease labels, and evidence tiers with configurable overlap.
- **Embeddings (`embeddings.py`):** Runs `sentence-transformers/all-MiniLM-L6-v2` on **CPU** (keeping GPU VRAM free for the LLM), with automatic local **TF-IDF + TruncatedSVD** fallback when offline.
- **Vector Store (`vector_store.py`):** FAISS `IndexFlatIP` (exact cosine similarity) or `IndexIVFFlat` (scalable).
- **Hybrid Reranker (`reranker.py`):** Pure-Python **BM25 Okapi** lexical scorer fused with FAISS dense scores via **Reciprocal Rank Fusion (RRF)** — boosts exact drug/gene matching (`SOD1`, `C9orf72`, `p-tau217`, `tenecteplase`).
- **Grounding & Citations (`grounding.py`, `pipeline.py`):** Enforces inline `[1]`, `[2]` citations, evidence-tier summaries, and deterministic extractive retrieval-only answers.

---

## Evaluation & Hallucination Analysis

Located in `src/neuromind/evaluation/`:

| Metric / Module | What It Measures |
|---|---|
| `perplexity.py` | Batched & exact sliding-window cross-entropy loss and perplexity |
| `qa_eval.py` | Neurological QA keyword recall, token F1, ROUGE-L, and exact match |
| `factuality.py` | Claim-level lexical support overlap against retrieved source passages |
| `citations.py` | Inline `[k]` citation validity, fabricated index detection, source coverage |
| `hallucination.py` | Composite risk score combining unsupported claims, fabricated cites, and absolutist medical wording |
| `zero_shot_gpt1.py` | GPT-1 Section 5 zero-shot MCQA, acceptability, and polarity probes |
| `benchmark_suite.py` & `reports.py` | Side-by-side comparison (`rag_only` vs. `llm_only` vs. `llm_plus_rag`) exported to Markdown & JSON |

> Automated metrics are **research diagnostics only** and never substitute for independent clinical validation.

---

## Project Structure

```text
nereus/
├── configs/
│   ├── data/
│   │   ├── diseases.yaml                 # 8 neurological diseases, MeSH queries & synonyms
│   │   └── sources.yaml                  # 150k fetch config, year windows & preprocessing
│   ├── eval/default_eval.yaml            # Perplexity, QA, and hallucination thresholds
│   ├── model/
│   │   ├── neuromind_micro.yaml          # 6.29M params (smoke/debug)
│   │   ├── neuromind_small.yaml          # 13.77M params (primary MX550 model)
│   │   ├── neuromind_gpt1_mini.yaml      # ~14M GPT-1-faithful preset (learned pos + LN + GELU)
│   │   ├── neuromind_medium.yaml         # 29.37M params (grad ckpt ceiling)
│   │   └── neuromind_hybrid_50m.yaml     # 43.59M params (GQA reference)
│   ├── rag/default_rag.yaml              # Chunking, CPU embeddings, FAISS, BM25 RRF
│   └── training/
│       ├── scratch_smoke.yaml            # Fast verification run
│       ├── scratch_small.yaml            # Full NeuroMind-Small recipe
│       ├── scratch_medium.yaml           # Memory-optimized Medium recipe
│       ├── gpt1_finetune.yaml            # Stage 2 GPT-1 joint objective (Eq. 5)
│       ├── lora_biogpt.yaml              # BioGPT (347M) LoRA adaptation
│       └── lora_gpt2.yaml                # GPT-2 (124M) baseline LoRA
├── src/neuromind/
│   ├── constants.py                      # Special tokens, diseases, evidence tiers, disclaimer
│   ├── schemas.py                        # Document, Chunk, Passage, Citation, QA, Result schemas
│   ├── config.py                         # YAML loader, deep merge, dot-path CLI overrides
│   ├── utils/                            # Hardware audit, memory guard, atomic ckpts, logging, seed
│   ├── data/
│   │   ├── sources/                      # PubMed, PMC OA, MedlinePlus, Local PDF, Seed corpus
│   │   ├── preprocessing/                # Cleaning, fast MinHash dedup, disease/evidence tagging
│   │   ├── builders/                     # Corpus, stratified split & QA benchmark builders
│   │   └── dataset.py                    # Memory-mapped BinaryTokenDataset
│   ├── tokenizer/                        # Streaming BPE trainer, wrapper, fertility, .bin shards
│   ├── model/                            # Norms, RoPE/Learned, MHA/GQA, FFN, Block, LM, Gen,
│   │                                     # GPT-1 task heads, HF adapter
│   ├── training/                         # Scheduler, AdamW groups, callbacks, Scratch/LoRA/GPT-1
│   ├── rag/                              # Loaders, chunker, embedder, FAISS, BM25+RRF, pipeline
│   ├── evaluation/                       # PPL, QA, factuality, citations, hallucination, zero-shot
│   ├── inference/                        # Unified NeuroMindEngine, safety checks, formatter
│   └── app/                              # Optional Streamlit workbench components
├── scripts/
│   ├── 01_audit_hardware.py              # Hardware, CUDA & VRAM/RAM budget estimator
│   ├── 02_fetch_corpus.py                # Streaming resumable corpus fetcher (--profile 150k)
│   ├── 03_build_corpus.py                # Clean, dedup, tag, split & QA benchmark export
│   ├── 04_train_tokenizer.py             # Train custom BPE tokenizer + fertility report
│   ├── 05_prepare_tokens.py              # Pretokenize splits into .bin shards
│   ├── 06_train_scratch.py               # Stage 1 causal LM pre-training (--resume supported)
│   ├── 07_train_lora.py                  # Approach 2 LoRA fine-tuning (BioGPT / GPT-2)
│   ├── 08_build_rag_index.py             # Chunk corpus/PDFs & build FAISS index
│   ├── 09_evaluate.py                    # Run comparative evaluation suite
│   ├── 10_generate.py                    # CLI inference (--mode llm_only | rag_only | llm_plus_rag)
│   ├── 11_finetune_gpt1_task.py          # Stage 2 GPT-1 discriminative fine-tuning
│   └── 12_gpt1_ablations.py              # Table 5 ablations, Fig. 2 layer transfer & zero-shot
├── tests/                                # Unit & integration test suite (pytest)
├── data/benchmarks/neuro_qa.jsonl        # Grounded 8-disease neurological QA benchmark
├── pyproject.toml                        # Editable package configuration
├── requirements.txt                      # Core Python dependencies
├── requirements-cuda.txt                 # CUDA PyTorch wheel instructions
└── README.md
```

---

## Installation & Setup

Python **3.12** is recommended for PyTorch CUDA wheel compatibility on Windows.

```powershell
# 1. Clone the repository
git clone https://github.com/Nandhini-2006/nereus.git
cd nereus

# 2. Create and activate a dedicated virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install CUDA-enabled PyTorch (for NVIDIA GPUs such as GeForce MX550)
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126

# 4. Install dependencies and Nereus in editable mode
pip install -r requirements.txt
pip install -e . --no-deps

# 5. Verify hardware and CUDA detection
python scripts/01_audit_hardware.py
```

*(Optional)* For a CPU-only quick test, skip step 3 and install standard `torch`. To speed up PubMed downloads from **3 → 10 requests/sec**, add a free NCBI API key in `configs/data/sources.yaml` or pass `--api-key YOUR_KEY` to `scripts/02_fetch_corpus.py`.

---

## End-to-End CLI Walkthrough

### 1. Audit Hardware & Memory Estimates
```powershell
python scripts/01_audit_hardware.py
```

### 2. Fetch & Build the Neurological Corpus
```powershell
# Offline smoke test (10 starter docs across 8 diseases)
python scripts/02_fetch_corpus.py --profile smoke

# Real PubMed + PMC OA + MedlinePlus fetch (resumable; safe to interrupt)
python scripts/02_fetch_corpus.py --profile starter    # ~4.5k docs (fast)
python scripts/02_fetch_corpus.py --profile large      # ~44k docs
python scripts/02_fetch_corpus.py --profile 150k       # 150,000 docs (1.5 lakh)
# Resume an interrupted run:
python scripts/02_fetch_corpus.py --profile 150k --resume

# Clean, deduplicate (fast MinHash), tag diseases/evidence, and split
python scripts/03_build_corpus.py
```

### 3. Train Custom BPE Tokenizer & Pretokenize Shards
```powershell
python scripts/04_train_tokenizer.py --vocab-size 8192
python scripts/05_prepare_tokens.py
```

### 4. Approach 1 — Stage 1 Generative Pre-Training (From Scratch)
```powershell
# Quick smoke check
python scripts/06_train_scratch.py --config configs/training/scratch_smoke.yaml

# Primary MX550 training run (~13.8M params)
python scripts/06_train_scratch.py --config configs/training/scratch_small.yaml

# Resume from latest atomic checkpoint
python scripts/06_train_scratch.py --config configs/training/scratch_small.yaml --resume

# Override any hyperparameter via dot notation
python scripts/06_train_scratch.py --config configs/training/scratch_small.yaml --override max_steps=6000 --override batch_size=2
```

### 5. Stage 2 — GPT-1 Discriminative Fine-Tuning & Ablations
```powershell
# Supported tasks: classification | evidence | entailment | similarity | multiple_choice
python scripts/11_finetune_gpt1_task.py --config configs/training/gpt1_finetune.yaml --task entailment --override pretrained_checkpoint=checkpoints/scratch/small/best.pt

# Reproduce Table 5 ablations, Fig. 2(left) layer transfer, and Section 5 zero-shot probes
python scripts/12_gpt1_ablations.py --config configs/training/gpt1_finetune.yaml --task entailment
```

### 6. Approach 2 — Pretrained Biomedical LoRA Fine-Tuning
```powershell
python scripts/07_train_lora.py --config configs/training/lora_biogpt.yaml
python scripts/07_train_lora.py --config configs/training/lora_gpt2.yaml
```

### 7. Build Decoupled FAISS RAG Index, Evaluate & Generate
```powershell
# Build CPU-side FAISS + BM25 RRF index
python scripts/08_build_rag_index.py

# Comparative evaluation (rag_only vs llm_only vs llm_plus_rag)
python scripts/09_evaluate.py --checkpoint checkpoints/scratch/small/best.pt

# CLI inference
python scripts/10_generate.py --mode rag_only --query "What causes Parkinson's disease and what is established therapy?"
python scripts/10_generate.py --mode llm_plus_rag --checkpoint checkpoints/scratch/small/best.pt --query "How is acute ischemic stroke differentiated from hemorrhagic stroke?"
python scripts/10_generate.py --mode llm_plus_rag --hf-model microsoft/biogpt --lora-dir checkpoints/lora/biogpt/adapter --query "Compare established treatments for multiple sclerosis."
```

---

## Current Corpus & Project Status (Honest Snapshot)

All pipeline modules and fixes are implemented. **No full training run has been executed yet** — only smoke tests have run so far.

- **Local Raw Corpus:** `143,868` PubMed abstracts fetched across 8 diseases (`348.7 MiB`, stored locally and gitignored).
- **Local Processed Corpus (`data/processed/corpus_stats.json`):** `138,655` documents after cleaning & dedup (`30.4M` words; `138,645` from PubMed + `10` starter seed docs; PMC OA and MedlinePlus currently contributed **0** documents).
- **Disease Balance (multi-label):** Alzheimer's `33,719` → Dementia `26,454` → Parkinson's `25,581` → Stroke `20,745` → MS `19,671` → ALS `19,554` → Epilepsy `19,220` → Huntington's `17,908`.
- **Evidence Tags (pre-fix run):** `95,340` (`68.8%`) were `"uncertain"`. Expanded PubMed publication-type, MeSH, and structured-abstract cues are now implemented in `evidence_tagging.py` — rebuild `03_build_corpus.py` to refresh counts.
- **Stage 1 / Stage 2 / LoRA:** Smoke-tested only (`6` steps on seed docs). No full benchmark numbers exist yet.
- **QA Benchmark:** Currently `10` seed-linked items (`data/benchmarks/neuro_qa.jsonl`); expanding to 100+ PMID-linked questions is planned in Phase 4.

### Review Fixes Applied (Dec 2026)
1. **Dependency pin:** `tokenizers>=0.20.0,<0.22.0` in `requirements.txt` and `pyproject.toml` (fixes `tokenizers 1.x` import breakage).
2. **MinHash/LSH deduplication:** Upgraded to vectorized **128-permutation NumPy MinHash (32 bands × 4 rows)** with no 64-entry bucket truncation cap.
3. **GPT-1 similarity & entailment scaling:** Bounded balanced pair sampling (`max_similarity_pairs=20,000`), O(N) disease grouping, and **hard same-disease / negated-term negatives**.
4. **GPT-1 disease masking:** Masks disease names & registry synonyms with `[DISEASE]` in classification and MCQA tasks to prevent keyword-spotting shortcuts.
5. **Strict checkpoint check:** `GPT1FineTuner` now raises `FileNotFoundError` when `use_pretrained=True` and the checkpoint path is missing (and `gpt1_finetune.yaml` defaults to `checkpoints/scratch/small/best.pt`).
6. **RAG pre-filtering & BM25 cache:** Filters apply before candidate truncation with dynamic FAISS expansion, and compact inverted-index BM25 persists to `bm25.pkl`.
7. **Fair evaluation & BPB:** Added tokenizer-agnostic **bits-per-byte (BPB)**, optional **NLI consistency hook**, and `N/A` grounding marks for `llm_only` (plus `.github/workflows/ci.yml`).

### Earlier Smoke-Test Check (Seed Docs Only)
- 6-step CPU smoke run (`4.33M` params, `fp32`, 10 seed docs): `val_loss` **6.2183 → 5.9644** (`~1,800 tok/s`, `~370 MiB RAM`). This verifies the training loop executes — it does **not** reflect model quality.

---

## Testing

```powershell
pytest -v
```

| Test File | What Is Verified |
|---|---|
| `tests/test_hardware_and_config.py` | Hardware report schema, exact analytical vs. actual param counts, VRAM estimator scaling |
| `tests/test_data_pipeline.py` | Medical text cleaning, exact + MinHash deduplication, 8-disease coverage, stratified split, PubMed XML parser |
| `tests/test_tokenizer.py` | BPE train/save/load roundtrip, medical term fertility, `.bin` streaming shard creation |
| `tests/test_model_architecture.py` | Weight tying, forward/loss shapes, **strict causality (zero future leakage)**, **KV-cache numerical equivalence**, learned pos / LN / GELU variant |
| `tests/test_training_and_checkpoint.py` | 1-batch overfitting & gradient flow, warmup-cosine LR schedule, atomic save/resume identity |
| `tests/test_gpt1_framework.py` | Eq. 5 exact joint loss, all 4 traversal-style heads, partial layer transfer, zero-shot probes, Stage 2 trainer smoke |
| `tests/test_rag_pipeline.py` | Chunking, offline FAISS+BM25 hybrid retrieval, disease filtering, citation grounding |
| `tests/test_evaluation.py` | Sliding-window perplexity, QA F1/ROUGE-L/keyword recall, fabricated citation & hallucination risk detection |

---

## Limitations & Roadmap

- A **14M–29M** parameter model trained from scratch is ideal for understanding Transformer internals, domain language modeling, and GPT-1 transfer experiments, **not** for competing with frontier biomedical LLMs on factual recall without RAG.
- `torch` in the initial audited environment was CPU-only; installing CUDA PyTorch (`requirements-cuda.txt`) is strongly recommended before training on 143k+ abstracts.
- Automated factuality, citation, and hallucination checks are lexical/structural heuristics — they cannot guarantee clinical accuracy.
- **Planned next steps:** Process and train on the full local `143,868` PubMed corpus with MX550 CUDA FP16 AMP, complete BioGPT LoRA comparison runs, expand the expert-curated neurological QA benchmark, and add PMC OA full-text batches.

---

## References & License

- Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018). *Improving Language Understanding by Generative Pre-Training*. OpenAI.
- Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS.
- Su, J., et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding*.
- Zhang, B., & Sennrich, R. (2019). *Root Mean Square Layer Normalization*. NeurIPS.
- Shazeer, N. (2020). *GLU Variants Improve Transformer*.
- Hu, E., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR.
- Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS.
- Luo, R., et al. (2022). *BioGPT: Generative Pre-trained Transformer for Biomedical Text Generation and Mining*.

Released under the [Apache License 2.0](LICENSE). Biomedical abstracts fetched by users remain subject to their respective publishers' and NCBI/NLM terms of use.

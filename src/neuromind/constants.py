"""Project-wide constants: special tokens, disease registry, and evidence tiers."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DISEASES_CONFIG = PROJECT_ROOT / "configs" / "data" / "diseases.yaml"
DEFAULT_SOURCES_CONFIG = PROJECT_ROOT / "configs" / "data" / "sources.yaml"
DEFAULT_RAG_CONFIG = PROJECT_ROOT / "configs" / "rag" / "default_rag.yaml"

# Special tokenizer tokens (consistent across BPE training, pretokenization, and model)
PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
UNK_TOKEN = "<|unk|>"
SEP_TOKEN = "<|sep|>"
DOC_START_TOKEN = "<|doc|>"
DOC_END_TOKEN = "<|/doc|>"
Q_TOKEN = "<|question|>"
A_TOKEN = "<|answer|>"
CTX_TOKEN = "<|context|>"

SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    UNK_TOKEN,
    SEP_TOKEN,
    DOC_START_TOKEN,
    DOC_END_TOKEN,
    Q_TOKEN,
    A_TOKEN,
    CTX_TOKEN,
)

# Eight core neurological diseases covered by NeuroMind
CORE_DISEASES: tuple[str, ...] = (
    "alzheimers",
    "parkinsons",
    "epilepsy",
    "multiple_sclerosis",
    "dementia",
    "als",
    "huntingtons",
    "stroke",
)

# Evidence tier labels distinguishing established clinical consensus vs emerging research
EVIDENCE_ESTABLISHED = "established"
EVIDENCE_MODERATE = "moderate_clinical"
EVIDENCE_EMERGING = "emerging_research"
EVIDENCE_PRECLINICAL = "preclinical"
EVIDENCE_UNCERTAIN = "uncertain"

EVIDENCE_TIERS: tuple[str, ...] = (
    EVIDENCE_ESTABLISHED,
    EVIDENCE_MODERATE,
    EVIDENCE_EMERGING,
    EVIDENCE_PRECLINICAL,
    EVIDENCE_UNCERTAIN,
)

MEDICAL_DISCLAIMER = (
    "Disclaimer: NeuroMind is an experimental research prototype for educational "
    "exploration of neurological literature and language modeling. It is NOT a medical "
    "device, has NOT been clinically validated, and must NOT be used for diagnosis, "
    "treatment decisions, or medical emergencies. Always consult a qualified "
    "neurologist or healthcare professional."
)

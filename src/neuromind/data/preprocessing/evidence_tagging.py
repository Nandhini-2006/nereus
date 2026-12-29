"""Heuristic evidence-tier classifier distinguishing established vs emerging research."""

from __future__ import annotations

from neuromind.constants import (
    EVIDENCE_EMERGING,
    EVIDENCE_ESTABLISHED,
    EVIDENCE_MODERATE,
    EVIDENCE_PRECLINICAL,
    EVIDENCE_UNCERTAIN,
)
from neuromind.schemas import DocumentRecord

_ESTABLISHED_PUB_TYPES = {
    "practice guideline",
    "guideline",
    "meta-analysis",
    "systematic review",
    "consensus development conference",
    "clinical overview",
    "patient education",
}

_MODERATE_PUB_TYPES = {
    "randomized controlled trial",
    "clinical trial",
    "clinical trial, phase iii",
    "multicenter study",
    "comparative study",
}

_PRECLINICAL_CUES = (
    "in mice",
    "mouse model",
    "murine model",
    "rat model",
    "in vitro",
    "cell line",
    "zebrafish",
    "drosophila",
    "transgenic mice",
    "animal model",
)

_EMERGING_CUES = (
    "preliminary",
    "investigational",
    "emerging",
    "unproven",
    "hypothesis",
    "pilot study",
    "phase i",
    "phase ii",
    "may modulate",
    "remains uncertain",
    "mixed trial results",
    "active clinical investigation",
    "further studies are needed",
)


def classify_evidence_level(doc: DocumentRecord) -> tuple[str, str]:
    """Assign an evidence tier label and human-readable rationale to a document."""
    pub_types_lower = {p.lower().strip() for p in doc.pub_types}
    text_lower = f"{doc.title} {doc.text}".lower()

    if doc.source == "medlineplus":
        return EVIDENCE_ESTABLISHED, "NIH/NLM MedlinePlus clinical overview"

    if pub_types_lower & _ESTABLISHED_PUB_TYPES:
        matched = sorted(pub_types_lower & _ESTABLISHED_PUB_TYPES)[0]
        return EVIDENCE_ESTABLISHED, f"Publication type indicates consensus/synthesis ({matched})"

    if pub_types_lower & {"preliminary study", "hypothesis", "case reports", "letter"}:
        matched = sorted(pub_types_lower & {"preliminary study", "hypothesis", "case reports", "letter"})[0]
        return EVIDENCE_EMERGING, f"Publication type indicates early/limited evidence ({matched})"

    if any(cue in text_lower for cue in _PRECLINICAL_CUES):
        return EVIDENCE_PRECLINICAL, "Contains preclinical/animal/in-vitro study cues"

    if pub_types_lower & _MODERATE_PUB_TYPES:
        matched = sorted(pub_types_lower & _MODERATE_PUB_TYPES)[0]
        return EVIDENCE_MODERATE, f"Controlled clinical study ({matched})"

    emerging_hits = [cue for cue in _EMERGING_CUES if cue in text_lower]
    if len(emerging_hits) >= 2:
        return EVIDENCE_EMERGING, f"Emerging/tentative phrasing detected ({', '.join(emerging_hits[:2])})"

    if "established" in text_lower and ("guideline" in text_lower or "standard" in text_lower):
        return EVIDENCE_MODERATE, "References established clinical guidance (single record)"

    return EVIDENCE_UNCERTAIN, "Insufficient metadata/publication-type cues for stronger classification"

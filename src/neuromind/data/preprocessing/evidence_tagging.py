"""Evidence-tier classifier using PubMed publication types, MeSH terms, and abstract cues.

Honest design note:
Heuristically classifies documents into five tiers (`established`, `moderate_clinical`,
`emerging_research`, `preclinical`, `uncertain`) while avoiding forced over-classification
when a record truly lacks study-design signals.
"""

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
    "network meta-analysis",
}

_MODERATE_PUB_TYPES = {
    "randomized controlled trial",
    "controlled clinical trial",
    "clinical trial",
    "clinical trial, phase iii",
    "clinical trial, phase iv",
    "multicenter study",
    "comparative study",
    "observational study",
    "validation study",
    "evaluation study",
    "pragmatic clinical trial",
    "review",
}

_EMERGING_PUB_TYPES = {
    "preliminary study",
    "hypothesis",
    "case reports",
    "letter",
    "clinical trial, phase i",
    "clinical trial, phase ii",
    "adaptive clinical trial",
    "preprint",
    "comment",
    "editorial",
}

_PRECLINICAL_MESH = {
    "animals",
    "mice",
    "rats",
    "disease models, animal",
    "cell line",
    "cells, cultured",
    "zebrafish",
    "drosophila",
    "mice, transgenic",
    "mice, knockout",
}

_PRECLINICAL_CUES = (
    "in mice",
    "mouse model",
    "murine model",
    "rat model",
    "in vitro",
    "cell line",
    "cell culture",
    "zebrafish",
    "drosophila",
    "transgenic mice",
    "knockout mice",
    "animal model",
    "in vivo",
    "organoid",
    "ipsc-derived",
    "rodent model",
    "primates",
)

_MODERATE_TEXT_CUES = (
    "randomized",
    "randomised",
    "double-blind",
    "placebo-controlled",
    "cohort study",
    "prospective study",
    "retrospective study",
    "case-control",
    "cross-sectional",
    "multicenter",
    "clinical trial",
    "longitudinal study",
    "meta-analysis",
    "systematic review",
    "patients were enrolled",
    "patients were recruited",
    "cox proportional",
    "odds ratio",
    "hazard ratio",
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
    "open-label",
    "proof-of-concept",
    "may modulate",
    "remains uncertain",
    "mixed trial results",
    "active clinical investigation",
    "further studies are needed",
    "warrants further investigation",
    "novel biomarker",
    "promising candidate",
    "early-stage",
)


def classify_evidence_level(doc: DocumentRecord) -> tuple[str, str]:
    """Assign an evidence tier label and rationale using PubMed metadata + abstract cues."""
    pub_types_lower = {p.lower().strip() for p in doc.pub_types}
    mesh_lower = {m.lower().strip() for m in doc.metadata.get("mesh_terms", [])}
    text_lower = f"{doc.title} {doc.text}".lower()

    if doc.source == "medlineplus":
        return EVIDENCE_ESTABLISHED, "NIH/NLM MedlinePlus clinical overview"

    # 1. Strongest synthesis/guideline publication types
    est_hit = pub_types_lower & _ESTABLISHED_PUB_TYPES
    if est_hit:
        matched = sorted(est_hit)[0]
        return EVIDENCE_ESTABLISHED, f"Publication type indicates consensus/synthesis ({matched})"

    # 2. Preclinical / animal / in-vitro MeSH or text signals (when not human meta-analysis)
    if (mesh_lower & _PRECLINICAL_MESH) and "humans" not in mesh_lower:
        matched = sorted(mesh_lower & _PRECLINICAL_MESH)[0]
        return EVIDENCE_PRECLINICAL, f"MeSH indicates non-human/preclinical study ({matched})"
    pre_hit = [cue for cue in _PRECLINICAL_CUES if cue in text_lower]
    if pre_hit and "randomized controlled trial" not in pub_types_lower:
        return EVIDENCE_PRECLINICAL, f"Preclinical/experimental cue detected ({pre_hit[0]})"

    # 3. Early-stage publication types
    em_pub = pub_types_lower & _EMERGING_PUB_TYPES
    if em_pub:
        matched = sorted(em_pub)[0]
        return EVIDENCE_EMERGING, f"Publication type indicates early/limited evidence ({matched})"

    # 4. Controlled/clinical/observational/review publication types
    mod_pub = pub_types_lower & _MODERATE_PUB_TYPES
    if mod_pub:
        matched = sorted(mod_pub)[0]
        if matched == "review":
            # Distinguish narrative reviews without systematic synthesis from trials
            if "systematic review" in text_lower or "meta-analysis" in text_lower:
                return EVIDENCE_ESTABLISHED, "Review abstract reports systematic review/meta-analysis"
            return EVIDENCE_MODERATE, "Published narrative/literature review"
        return EVIDENCE_MODERATE, f"Clinical/observational publication type ({matched})"

    # 5. Structured abstract cues
    if "systematic review" in text_lower or "meta-analysis" in text_lower:
        return EVIDENCE_ESTABLISHED, "Abstract reports systematic review/meta-analysis"
    mod_cues = [cue for cue in _MODERATE_TEXT_CUES if cue in text_lower]
    if len(mod_cues) >= 2:
        return EVIDENCE_MODERATE, f"Clinical study design cues ({', '.join(mod_cues[:2])})"
    emerging_hits = [cue for cue in _EMERGING_CUES if cue in text_lower]
    if len(emerging_hits) >= 2:
        return EVIDENCE_EMERGING, f"Emerging/tentative phrasing ({', '.join(emerging_hits[:2])})"
    if mod_cues:
        return EVIDENCE_MODERATE, f"Single clinical study design cue ({mod_cues[0]})"
    if emerging_hits:
        return EVIDENCE_EMERGING, f"Emerging research cue ({emerging_hits[0]})"

    if "established" in text_lower and ("guideline" in text_lower or "standard" in text_lower):
        return EVIDENCE_MODERATE, "References established clinical guidance"

    return EVIDENCE_UNCERTAIN, "Insufficient publication-type, MeSH, or study-design cues"

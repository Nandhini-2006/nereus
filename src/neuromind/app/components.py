"""Reusable Streamlit UI components for NeuroMind."""

from __future__ import annotations

import streamlit as st

from neuromind.schemas import Citation

_TIER_BADGE = {
    "established": "🟢 Established",
    "moderate_clinical": "🔵 Moderate Clinical",
    "emerging_research": "🟠 Emerging Research",
    "preclinical": "🟣 Preclinical",
    "uncertain": "⚪ Uncertain",
}


def render_citation_card(citation: Citation) -> None:
    badge = _TIER_BADGE.get(citation.evidence_level, citation.evidence_level)
    yr = f" ({citation.year})" if citation.year else ""
    with st.expander(f"[{citation.index}] {citation.title}{yr} — {badge}"):
        st.caption(f"Source: `{citation.source}` | Doc ID: `{citation.doc_id}`")
        if citation.snippet:
            st.write(citation.snippet)
        if citation.url:
            st.markdown(f"[Open source]({citation.url})")

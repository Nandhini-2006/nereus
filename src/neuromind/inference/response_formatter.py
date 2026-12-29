"""Format structured GenerationResult objects for CLI or Markdown display."""

from __future__ import annotations

from neuromind.schemas import GenerationResult


def format_result_markdown(result: GenerationResult) -> str:
    parts: list[str] = []
    for w in result.warnings:
        parts.append(f"**Warning:** {w}\n")
    parts.append(result.answer.strip())
    if result.evidence_summary:
        parts.append(f"\n\n*{result.evidence_summary}*")
    if result.citations:
        parts.append("\n\n**References:**")
        for c in result.citations:
            yr = f" ({c.year})" if c.year else ""
            src = f"[{c.source}]"
            url_part = f" — {c.url}" if c.url else ""
            parts.append(
                f"\n- **[{c.index}]** {c.title}{yr} {src} *({c.evidence_level})*{url_part}"
            )
    parts.append(f"\n\n_{result.disclaimer}_")
    return "".join(parts)

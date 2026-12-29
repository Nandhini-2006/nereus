"""Generate Markdown and JSON evaluation reports with clinical validation caveats."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from neuromind.constants import MEDICAL_DISCLAIMER
from neuromind.utils.io_utils import write_json


def generate_markdown_report(
    mode_results: list[dict[str, Any]],
    output_dir: str | Path,
    perplexity_stats: dict[str, Any] | None = None,
    report_name: str = "eval_report",
) -> tuple[Path, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{report_name}.json"
    md_path = out / f"{report_name}.md"

    payload = {
        "perplexity": perplexity_stats or {},
        "modes": mode_results,
        "disclaimer": MEDICAL_DISCLAIMER,
    }
    write_json(payload, json_path)

    lines = [
        "# NeuroMind Evaluation Report",
        "",
        f"> {MEDICAL_DISCLAIMER}",
        "",
    ]
    if perplexity_stats:
        lines.extend(
            [
                "## Language Modeling Perplexity",
                "",
                "| Model | Split | Loss | Perplexity | Tokens |",
                "|---|---|---|---|---|",
            ]
        )
        for label, stat in perplexity_stats.items():
            lines.append(
                f"| {label} | {stat.get('split', 'val')} | {stat.get('loss', 'N/A')} | "
                f"{stat.get('perplexity', 'N/A')} | {stat.get('tokens', 0)} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Neurological QA & Grounding Comparison",
            "",
            "| Mode | Model | Keyword Recall | Token F1 | ROUGE-L | Consistency | Cite Precision | Unsup. Rate | Hit@K | Latency (ms) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for res in mode_results:
        s = res["summary"]
        hit = f"{s['retrieval_hit_rate']:.2%}" if s.get("retrieval_hit_rate") is not None else "—"
        cons = f"{s['avg_consistency']:.2%}" if s.get("avg_consistency") is not None else "—"
        cp = f"{s['avg_citation_precision']:.2%}" if s.get("avg_citation_precision") is not None else "—"
        ur = f"{s['avg_unsupported_rate']:.2%}" if s.get("avg_unsupported_rate") is not None else "—"
        lines.append(
            f"| `{s['mode']}` | {s['model_name']} | {s['avg_keyword_recall']:.2%} | "
            f"{s['avg_token_f1']:.3f} | {s['avg_rouge_l']:.3f} | {cons} | "
            f"{cp} | {ur} | {hit} | "
            f"{s['avg_latency_ms']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Notes on Limitations & Fair Comparison",
            "",
            "- Compare `llm_only`, `rag_only`, and `llm_plus_rag` primarily on **QA metrics** (Keyword Recall, Token F1, ROUGE-L).",
            "- `rag_only` copies retrieved sentences directly, so lexical-overlap consistency and citation precision favor it by design.",
            "- `llm_only` receives no retrieved passages, so grounding metrics are reported as `—` (N/A) rather than penalized.",
            "- Raw perplexity is **not** comparable across different tokenizers; compare **bits-per-byte (BPB)** when benchmarking NeuroMind vs. GPT-2 vs. BioGPT.",
            "- Automated heuristics do **not** measure clinical safety, diagnostic accuracy, or real-world efficacy.",
            "- Any medical use requires independent clinical validation by qualified neurologists.",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path, json_path

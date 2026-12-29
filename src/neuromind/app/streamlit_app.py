"""NeuroMind Streamlit Chat & Research Workbench.

Run with:
    streamlit run src/neuromind/app/streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from neuromind.app.components import render_citation_card
from neuromind.app.pages_data import load_corpus_stats, load_eval_reports, load_training_curves
from neuromind.constants import CORE_DISEASES, EVIDENCE_TIERS, MEDICAL_DISCLAIMER
from neuromind.inference.engine import NeuroMindEngine
from neuromind.utils.hardware import audit_hardware


def _discover_checkpoints(root: str = "checkpoints/scratch") -> list[str]:
    p = Path(root)
    if not p.exists():
        return []
    return [str(pt) for pt in sorted(p.rglob("*.pt"))]


@st.cache_resource(show_spinner=False)
def _get_engine(
    mode_backend: str,
    ckpt_path: str,
    tokenizer_dir: str,
    hf_model: str,
    lora_dir: str,
    rag_dir: str,
    use_rag: bool,
) -> NeuroMindEngine:
    engine = NeuroMindEngine(device="auto", precision="auto")
    if mode_backend == "NeuroMind Scratch" and ckpt_path and Path(ckpt_path).exists():
        engine.load_scratch(ckpt_path, tokenizer_dir)
    elif mode_backend == "Pretrained HF / LoRA" and hf_model:
        adapter = lora_dir if (lora_dir and Path(lora_dir).exists()) else None
        engine.load_hf(hf_model, adapter_path=adapter)
    if use_rag and rag_dir and Path(rag_dir).exists():
        engine.load_rag(rag_dir, use_hybrid_rrf=True)
    return engine


def main() -> None:
    st.set_page_config(page_title="NeuroMind", page_icon="🧠", layout="wide")
    st.title("🧠 NeuroMind — Neurological Domain LLM Workbench")
    st.warning(MEDICAL_DISCLAIMER)

    with st.sidebar:
        st.header("Configuration")
        backend = st.radio(
            "Inference Mode",
            ["RAG Only (Extractive)", "NeuroMind Scratch", "Pretrained HF / LoRA"],
            index=0,
        )
        use_rag = st.toggle("Enable RAG Retrieval", value=True)
        rag_dir = st.text_input("FAISS Index Dir", value="data/rag_index")
        top_k = st.slider("Retrieved Passages (top_k)", 1, 10, 4)

        disease_filter = st.selectbox("Disease Filter", ["all", *CORE_DISEASES])
        evidence_filter = st.multiselect("Evidence Tier Filter", list(EVIDENCE_TIERS), default=[])

        ckpt_path = ""
        tokenizer_dir = "artifacts/tokenizer"
        hf_model = "microsoft/biogpt"
        lora_dir = ""

        if backend == "NeuroMind Scratch":
            ckpts = _discover_checkpoints()
            ckpt_path = st.selectbox("Checkpoint", ckpts) if ckpts else st.text_input("Checkpoint path", "")
            tokenizer_dir = st.text_input("Tokenizer Dir", value="artifacts/tokenizer")
        elif backend == "Pretrained HF / LoRA":
            hf_model = st.text_input("HF Model ID", value="microsoft/biogpt")
            lora_dir = st.text_input("LoRA Adapter Dir (optional)", value="")

        temperature = st.slider("Temperature", 0.0, 1.2, 0.2, 0.05)
        max_tokens = st.slider("Max New Tokens", 32, 320, 128, 16)

    tab_chat, tab_corpus, tab_train, tab_eval, tab_hw = st.tabs(
        ["Chat", "Corpus & Sources", "Training Curves", "Evaluation Reports", "Hardware"]
    )

    with tab_chat:
        if "messages" not in st.session_state:
            st.session_state.messages = []

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("citations"):
                    for c in msg["citations"]:
                        render_citation_card(c)

        prompt = st.chat_input("Ask a question about neurological diseases...")
        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                try:
                    engine = _get_engine(backend, ckpt_path, tokenizer_dir, hf_model, lora_dir, rag_dir, use_rag)
                    if backend == "RAG Only (Extractive)":
                        run_mode = "rag_only"
                    elif use_rag:
                        run_mode = "llm_plus_rag"
                    else:
                        run_mode = "llm_only"

                    res = engine.answer(
                        query=prompt,
                        mode=run_mode,
                        top_k=top_k,
                        disease_filter=disease_filter,
                        evidence_filter=evidence_filter or None,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                    )
                    for w in res.warnings:
                        st.error(w)
                    st.markdown(res.answer)
                    if res.evidence_summary:
                        st.caption(f"{res.evidence_summary} | Mode: `{res.mode}` | {res.latency_ms:.0f} ms")
                    for c in res.citations:
                        render_citation_card(c)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": res.answer, "citations": res.citations}
                    )
                except Exception as exc:
                    st.error(f"Could not run inference: {exc}")

    with tab_corpus:
        stats = load_corpus_stats()
        if not stats:
            st.info("No corpus stats found yet. Run `scripts/02_fetch_corpus.py` and `scripts/03_build_corpus.py`.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Final Documents", stats.get("final_count", 0))
            c2.metric("Total Words", f"{stats.get('total_words', 0):,}")
            c3.metric("Duplicates Removed", stats.get("duplicates_removed", 0))
            st.subheader("By Neurological Disease")
            st.bar_chart(stats.get("by_disease", {}))
            st.subheader("By Evidence Tier")
            st.bar_chart(stats.get("by_evidence_level", {}))

    with tab_train:
        curves = load_training_curves()
        if not curves:
            st.info("No training logs found in `artifacts/logs/`.")
        else:
            name = st.selectbox("Select Run", list(curves.keys()))
            df = curves[name]
            if "event" in df.columns:
                tr = df[df["event"] == "train"]
                ev = df[df["event"] == "eval"]
                if not tr.empty and "train_loss" in tr.columns:
                    st.line_chart(tr.set_index("step")["train_loss"])
                if not ev.empty and "val_loss" in ev.columns:
                    st.line_chart(ev.dropna(subset=["val_loss"]).set_index("step")["val_loss"])
            else:
                st.dataframe(df)

    with tab_eval:
        reports = load_eval_reports()
        if not reports:
            st.info("No evaluation reports found yet. Run `scripts/09_evaluate.py`.")
        else:
            for stem, rep in reports:
                st.subheader(stem)
                for m in rep.get("modes", []):
                    st.json(m.get("summary", {}))

    with tab_hw:
        hw = audit_hardware()
        st.json(hw.to_dict())


if __name__ == "__main__":
    main()

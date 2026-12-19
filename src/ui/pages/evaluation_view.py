"""Page 6: Quantitative Evaluation across Train, Validation, and Held-Out Test Splits."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.evaluation.evaluator import ForensicEvaluator, load_split_manifest
from src.evidence.correlator import ContextualEvidenceEngine
from src.rag.gemini_client import GeminiClient
from src.rag.generator import ForensicRAGGenerator
from src.retrieval.retriever import ForensicRetriever
from src.retrieval.vector_store import ForensicVectorStore
from src.ui.styles import render_page_header
from src.utils.config import DEFAULT_GEMINI_MODEL, DEFAULT_TOP_K, get_secret_status


def render_evaluation_view() -> None:
    render_page_header(
        "Evaluation Benchmark (Train / Validation / Held-Out Test)",
        "Measure retrieval recall, MRR, contradiction detection, citation precision, answer alignment, and abstention behaviour on the structured evaluation splits.",
    )

    manifest = load_split_manifest()
    counts = manifest.get("counts", {"train": 27, "validation": 8, "test": 5})

    st.info(
        "**Evaluation Methodology:** Pretrained `all-MiniLM-L6-v2` + FAISS RAG and Gemini are evaluated without "
        "fine-tuning on the test set. Use **train** (27) and **validation** (8) for iterative tuning; "
        "run the **test** (5) split only after freezing pipeline parameters."
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        split_choice = st.selectbox(
            "Question Split",
            options=["validation", "train", "test"],
            format_func=lambda s: f"{s.title()} ({counts.get(s, '?')} questions)"
            + (" — Held-Out" if s == "test" else ""),
        )
    with col2:
        eval_top_k = st.number_input("Top-K Retrieval", min_value=1, max_value=15, value=DEFAULT_TOP_K)
    with col3:
        run_llm = st.checkbox("Include Gemini Answer, Citation & Abstention Scoring", value=False)
    with col4:
        max_q = st.number_input("Max Questions (0 = all)", min_value=0, max_value=40, value=0)

    if split_choice == "test":
        st.warning("You selected the **held-out test split**. Do not use these results to tune retrieval or prompt thresholds.")

    secret_status = get_secret_status()
    if run_llm and not secret_status.configured:
        st.error(secret_status.message)

    if st.button("Run Evaluation", type="primary"):
        if run_llm and not secret_status.configured:
            st.stop()

        vector_store: ForensicVectorStore = st.session_state["vector_store"]
        evidence_engine: ContextualEvidenceEngine = st.session_state["evidence_engine"]
        retriever = ForensicRetriever(vector_store)
        model_name = str(st.session_state.get("gemini_model", DEFAULT_GEMINI_MODEL))
        generator = ForensicRAGGenerator(client=GeminiClient(model_name=model_name)) if run_llm else None

        evaluator = ForensicEvaluator(
            retriever=retriever,
            evidence_engine=evidence_engine,
            generator=generator,
        )
        with st.spinner(f"Evaluating '{split_choice}' split..."):
            report = evaluator.evaluate_split(
                split_name=split_choice,
                top_k=int(eval_top_k),
                run_llm=run_llm,
                max_questions=int(max_q) if max_q > 0 else None,
            )
        st.session_state["last_eval_report"] = report

    report = st.session_state.get("last_eval_report")
    if report is None:
        return

    st.markdown("---")
    st.subheader(f"Results — `{report.split_name}` split ({report.num_questions} questions, top_k={report.top_k})")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Supporting Doc Recall@k", f"{report.retrieval_doc_recall:.1%}")
    m2.metric("Document Hit Rate@k", f"{report.retrieval_hit_rate:.1%}")
    m3.metric("Retrieval MRR", f"{report.retrieval_mrr:.3f}")
    m4.metric(
        "Contradiction Detection",
        f"{report.contradiction_detection_rate:.1%}" if report.contradiction_detection_rate is not None else "N/A",
    )

    if report.used_llm:
        l1, l2, l3, l4 = st.columns(4)
        l1.metric("Abstention F1", f"{report.abstention_f1:.3f}" if report.abstention_f1 is not None else "N/A")
        l2.metric("Citation Precision", f"{report.citation_precision:.1%}" if report.citation_precision is not None else "N/A")
        l3.metric("Answer Semantic Sim.", f"{report.mean_answer_similarity:.3f}" if report.mean_answer_similarity is not None else "N/A")
        l4.metric("Answer Token F1", f"{report.mean_answer_token_f1:.3f}" if report.mean_answer_token_f1 is not None else "N/A")

    if report.category_breakdown:
        df_cat = pd.DataFrame(
            [
                {
                    "Category": cat,
                    "Questions": int(vals["count"]),
                    "Doc Recall": vals["doc_recall"],
                    "MRR": vals["mrr"],
                }
                for cat, vals in report.category_breakdown.items()
            ]
        )
        fig = px.bar(
            df_cat,
            x="Category",
            y=["Doc Recall", "MRR"],
            barmode="group",
            title="Retrieval Quality by Question Category",
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#111827",
            plot_bgcolor="#111827",
            height=320,
            yaxis_range=[0, 1.05],
        )
        st.plotly_chart(fig, use_container_width=True)

    rows = []
    for r in report.results:
        row = {
            "ID": r.question_id,
            "Category": r.category,
            "Question": r.question,
            "Expected Docs": ", ".join(r.expected_doc_ids),
            "Retrieved Docs": ", ".join(r.retrieved_doc_ids),
            "Doc Recall": r.doc_recall,
            "MRR": r.mrr,
            "Expected Abstain": r.expected_abstention,
            "Contradiction Flagged": r.contradiction_detected,
        }
        if report.used_llm:
            row["Predicted Abstain"] = r.predicted_abstained
            row["Citation Prec."] = r.citation_precision
            row["Answer Sim."] = r.answer_similarity
            row["Generated Answer"] = r.generated_answer or r.error or ""
        rows.append(row)

    st.subheader("Per-Question Audit Table")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("Metric Limitations & Methodological Notes", expanded=False):
        st.markdown(
            """
            - **Corpus scale:** FQ-2026-001 is a compact synthetic benchmark (30 documents, 40 total questions across splits). Metrics reflect prototype behaviour on this case rather than general forensic performance.
            - **Automated answer similarity:** Cosine similarity and token F1 against concise reference answers can penalize verbose or differently phrased grounded answers that remain factually accurate.
            - **Pretrained RAG architecture:** No LLM fine-tuning is performed; improvements come from chunking, hybrid ID/dense retrieval, structured CSV matching, and prompt constraints.
            - **Abstention sensitivity:** Changing similarity thresholds or Gemini prompts should be validated on the `validation` split before running the `test` split once.
            """
        )

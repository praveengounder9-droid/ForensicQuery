"""Page 3: Ask ForensicQuery — grounded RAG question answering with citations and abstention."""

from __future__ import annotations

import streamlit as st

from src.ingestion.loader import IngestionReport
from src.ui.state import run_forensic_query
from src.ui.styles import doc_badges_html, label_badge_html, render_page_header
from src.utils.config import get_secret_status

SAMPLE_QUESTIONS = [
    "Where was Alex Morgan around 9:30 PM?",
    "Which accounts differ about Alex's whereabouts around 9:30 PM?",
    "What limitation is stated for the mobile location record?",
    "What happened shortly after the 9:30 PM network event?",
    "What is the exact GPS coordinate of DEV-01 at 9:30 PM?",
    "Did the laboratory find Alex's DNA on EV-003?",
    "What was said during the 9:32 PM call?",
]


def render_ask_query() -> None:
    render_page_header(
        "Ask ForensicQuery",
        "Ask natural-language investigative questions. Answers are strictly grounded in retrieved case documents with verified citations and explicit abstention when proof is missing.",
    )

    secret_status = get_secret_status()
    if not secret_status.configured:
        st.warning(secret_status.message)

    report: IngestionReport = st.session_state["ingestion_report"]
    all_categories = sorted({d.document_type for d in report.documents})

    st.markdown("**Quick Sample Questions (for immediate demo):**")
    cols = st.columns(4)
    for idx, sample in enumerate(SAMPLE_QUESTIONS):
        with cols[idx % 4]:
            if st.button(sample, key=f"sample_q_{idx}", use_container_width=True):
                st.session_state["query_input_box"] = sample

    with st.form("ask_forensic_form", clear_on_submit=False):
        question = st.text_area(
            "Investigative Question",
            key="query_input_box",
            placeholder="e.g. Where was Alex Morgan around 9:30 PM?",
            height=90,
        )
        c1, c2 = st.columns([2.2, 1])
        with c1:
            cat_filter = st.multiselect(
                "Optional Evidence Category Filter",
                options=all_categories,
                default=[],
                format_func=lambda x: x.replace("_", " ").title(),
            )
        with c2:
            st.markdown("<br>", unsafe_allow_html=True)
            submitted = st.form_submit_button("Analyze Evidence", type="primary", use_container_width=True)

    if submitted:
        if not question or not question.strip():
            st.warning("Please enter a forensic question first.")
        else:
            with st.spinner("Retrieving relevant evidence passages, correlating records, and consulting Gemini..."):
                run_forensic_query(question.strip(), category_filters=cat_filter)

    last_item = st.session_state.get("last_result")
    if last_item is None:
        return

    ans = last_item.answer
    discovery = last_item.discovery

    st.markdown("---")
    st.subheader("Evidence-Grounded Answer")

    if ans.error:
        st.error(
            f"**Gemini API Unavailable:** {ans.error}  \n"
            "No fabricated answer has been generated. Retrieved passages and contextual evidence analysis remain visible below."
        )
    elif ans.abstained:
        st.markdown(
            f"""<div class="fq-abstain-box">
                {label_badge_html("Insufficient Evidence")}
                <span style="color:#FBBF24; font-weight:600;">Abstention / Insufficient Proof Triggered</span>
                <p style="margin-top:0.55rem; margin-bottom:0.2rem; color:#F3F4F6;">{ans.answer}</p>
            </div>""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""<div class="fq-answer-box">
                {label_badge_html("Supporting Evidence")}
                <span style="color:#34D399; font-weight:600;">Grounded Answer ({ans.model_used})</span>
                <p style="margin-top:0.55rem; margin-bottom:0.2rem; color:#F3F4F6;">{ans.answer}</p>
            </div>""",
            unsafe_allow_html=True,
        )

    if ans.limitations:
        with st.expander("Stated Limitations & Uncertainties", expanded=True):
            for lim in ans.limitations:
                st.markdown(f"- {lim}")

    if ans.unverified_citations:
        st.warning(
            f"Filtered unverified citation reference(s) not present in retrieved chunks: "
            f"{', '.join(ans.unverified_citations)}"
        )

    col_cit, col_ctx = st.columns([1.2, 1])
    with col_cit:
        st.subheader("Verified Source Citations")
        if not ans.verified_citations:
            st.caption("No direct document citations verified for this response.")
        else:
            for cit in ans.verified_citations:
                with st.expander(
                    f"[{cit.document_id}] {cit.title} — Relevance: {cit.score:.3f}",
                    expanded=True,
                ):
                    st.caption(f"Category: {cit.document_type} | Date: {cit.date}")
                    st.code(cit.excerpt, language="text")

    with col_ctx:
        st.subheader("Contextual Discovery Snapshot")
        if not discovery.findings:
            st.caption("No additional contextual findings detected.")
        else:
            for finding in discovery.findings[:4]:
                st.markdown(
                    f"""<div class="fq-card">
                        {label_badge_html(finding.label)}<br>
                        <strong>{finding.title}</strong><br>
                        <span style="font-size:0.88rem; color:#CBD5E1;">{finding.explanation}</span><br>
                        <div style="margin-top:0.4rem;">{doc_badges_html(finding.source_documents)}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            if st.button("Open Full Contextual Discovery View", use_container_width=True):
                st.session_state["active_page"] = "Contextual Evidence Discovery"
                st.rerun()

    st.subheader(f"Retrieved Evidence Passages ({len(ans.retrieved_chunks)})")
    if not ans.retrieved_chunks:
        st.info("No passages exceeded the current similarity threshold.")
    else:
        for rank, hit in enumerate(ans.retrieved_chunks, start=1):
            with st.expander(
                f"#{rank} | {hit.document_id} ({hit.document_type}) | Score: {hit.score:.3f} | {hit.match_reason}",
                expanded=False,
            ):
                st.caption(
                    f"Title: {hit.title} | Date: {hit.date} | Semantic: {hit.semantic_score:.3f} | "
                    f"Lexical/ID Boost: +{hit.lexical_bonus:.3f}"
                )
                st.code(hit.text, language="text")

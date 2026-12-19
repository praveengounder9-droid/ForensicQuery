"""Page 1: Dashboard overview of the active forensic case, index stats, and quick navigation."""

from __future__ import annotations

from collections import Counter

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ingestion.loader import IngestionReport
from src.retrieval.vector_store import ForensicVectorStore
from src.ui.state import QueryHistoryItem, get_cached_structured_store
from src.ui.styles import render_page_header


def render_dashboard() -> None:
    render_page_header(
        "ForensicQuery — Evidence Intelligence Dashboard",
        "AI-powered forensic evidence retrieval, cross-document correlation, contradiction detection, and timeline reconstruction.",
    )

    report: IngestionReport = st.session_state["ingestion_report"]
    vector_store: ForensicVectorStore = st.session_state["vector_store"]
    store = get_cached_structured_store()
    history: list[QueryHistoryItem] = st.session_state.get("query_history", [])

    categories = Counter(doc.document_type for doc in report.documents)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"""<div class="fq-kpi">
                <div class="fq-kpi-label">Active Case ID</div>
                <div class="fq-kpi-value">{st.session_state.get('selected_case_id', 'FQ-2026-001')}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""<div class="fq-kpi">
                <div class="fq-kpi-label">Indexed Documents</div>
                <div class="fq-kpi-value">{len(report.documents)}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""<div class="fq-kpi">
                <div class="fq-kpi-label">Evidence Categories</div>
                <div class="fq-kpi-value">{len(categories)}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f"""<div class="fq-kpi">
                <div class="fq-kpi-label">Indexed Chunks</div>
                <div class="fq-kpi-value">{len(vector_store.chunks)}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Evidence Category Distribution")
        if categories:
            df_cat = pd.DataFrame(
                [
                    {"Category": k.replace("_", " ").title(), "Documents": v}
                    for k, v in sorted(categories.items(), key=lambda x: (-x[1], x[0]))
                ]
            )
            fig = px.bar(
                df_cat,
                x="Documents",
                y="Category",
                orientation="h",
                color="Documents",
                color_continuous_scale=["#0284C7", "#38BDF8"],
                text="Documents",
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#111827",
                plot_bgcolor="#111827",
                margin=dict(l=10, r=10, t=20, b=10),
                coloraxis_showscale=False,
                height=320,
                yaxis=dict(categoryorder="total ascending"),
            )
            st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Case Brief & Quick Access")
        st.markdown(
            """
            <div class="fq-card">
                <strong>Case FQ-2026-001 (Synthetic Demonstration Corpus)</strong><br>
                Missing-person timeline investigation involving <strong>Alex Morgan (P001)</strong> on
                <code>2026-10-13</code>. Records span police reports, witness statements, CCTV logs,
                broad cell-sector mobile events, call metadata, interviews, message transcripts, and
                forensic notes. All data is fictional and intentionally contains uncertainty and conflicting accounts.
            </div>
            """,
            unsafe_allow_html=True,
        )

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Ask ForensicQuery", use_container_width=True, type="primary"):
                st.session_state["active_page"] = "Ask ForensicQuery"
                st.rerun()
            if st.button("Case Documents", use_container_width=True):
                st.session_state["active_page"] = "Case Documents"
                st.rerun()
        with b2:
            if st.button("Contextual Discovery", use_container_width=True):
                st.session_state["active_page"] = "Contextual Evidence Discovery"
                st.rerun()
            if st.button("Event Timeline", use_container_width=True):
                st.session_state["active_page"] = "Timeline"
                st.rerun()

        st.caption(
            f"Structured tables loaded: {len(store.persons)} persons, {len(store.devices)} devices, "
            f"{len(store.locations)} locations, {len(store.events)} normalized events."
        )

    st.subheader("Recent Questions")
    if not history:
        st.info("No questions asked yet in this session. Open **Ask ForensicQuery** to query the case file.")
    else:
        for idx, item in enumerate(history[:5]):
            with st.container():
                st.markdown(
                    f"**Q{idx + 1}:** {item.question}  "
                    f"— *Citations:* {', '.join(c.document_id for c in item.answer.verified_citations) or 'None / Abstained'}"
                )

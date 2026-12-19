"""Page 5: Chronological Event Timeline with clock drift and conflict highlights."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.evidence.timeline import build_case_timeline
from src.ingestion.loader import IngestionReport
from src.ui.state import get_cached_structured_store
from src.ui.styles import doc_badges_html, render_page_header


def render_timeline_view() -> None:
    render_page_header(
        "Case Event Timeline",
        "Chronological reconstruction across structured logs, witness accounts, CCTV, mobile sector events, calls, and messages — preserving timestamp uncertainty and conflicting narratives.",
    )

    report: IngestionReport = st.session_state["ingestion_report"]
    store = get_cached_structured_store()
    events = build_case_timeline(store=store, documents=report.documents)

    if not events:
        st.info("No timestamped events available.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        only_conflicts = st.checkbox("Highlight conflicting / overlapping ~9:30 PM accounts only", value=False)
    with c2:
        event_types = sorted({e.event_type for e in events})
        selected_types = st.multiselect("Filter Event Types", options=event_types, default=event_types)
    with c3:
        entity_search = st.text_input("Filter by Person, Device, or Source ID", placeholder="e.g. Alex, DEV-01, CCTV-003")

    filtered = []
    for ev in events:
        if ev.event_type not in selected_types:
            continue
        if only_conflicts and not ev.has_conflict:
            continue
        if entity_search.strip():
            q = entity_search.strip().lower()
            blob = f"{ev.description} {' '.join(ev.entities)} {ev.location} {ev.source_document}".lower()
            if q not in blob:
                continue
        filtered.append(ev)

    st.caption(f"Showing {len(filtered)} of {len(events)} chronological records. Note: CAM-03 clock may be ~4 minutes fast; witness estimates may vary by ±10–15 minutes.")

    if filtered:
        df_plot = pd.DataFrame(
            [
                {
                    "Time": ev.normalized_dt,
                    "Time Label": ev.display_time,
                    "Source": ev.source_document,
                    "Event": ev.event_type,
                    "Location": ev.location,
                    "Status": "Conflicting Account" if ev.has_conflict else ("Uncertain / Approximate" if ev.is_uncertain else "Standard Record"),
                    "Description": ev.description,
                    "Confidence Note": ev.confidence_note,
                }
                for ev in filtered
            ]
        )
        fig = px.scatter(
            df_plot,
            x="Time",
            y="Location",
            color="Status",
            text="Source",
            hover_data=["Time Label", "Event", "Description", "Confidence Note"],
            color_discrete_map={
                "Conflicting Account": "#F87171",
                "Uncertain / Approximate": "#FBBF24",
                "Standard Record": "#38BDF8",
            },
        )
        fig.update_traces(marker=dict(size=13), textposition="top center")
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#111827",
            plot_bgcolor="#111827",
            height=360,
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Chronological Evidence Ledger")
        for ev in filtered:
            border = "#EF4444" if ev.has_conflict else ("#F59E0B" if ev.is_uncertain else "#38BDF8")
            adj_html = (
                f"<div style='color:#FBBF24; font-size:0.84rem;'><strong>Clock/Overlap Note:</strong> {ev.adjusted_note}</div>"
                if ev.adjusted_note
                else ""
            )
            st.markdown(
                f"""<div class="fq-card" style="border-left: 4px solid {border};">
                    <div style="display:flex; justify-content:space-between; flex-wrap:wrap;">
                        <strong>{ev.display_time} &nbsp;|&nbsp; {ev.event_type}</strong>
                        <span>{doc_badges_html([ev.source_document])}</span>
                    </div>
                    <div style="color:#E5E7EB; margin-top:0.3rem;">{ev.description}</div>
                    <div style="color:#94A3B8; font-size:0.85rem; margin-top:0.25rem;">
                        <strong>Entities:</strong> {', '.join(ev.entities)} &nbsp;|&nbsp;
                        <strong>Location:</strong> {ev.location} &nbsp;|&nbsp;
                        <strong>Raw Timestamp:</strong> <code>{ev.raw_timestamp}</code>
                    </div>
                    <div style="color:#CBD5E1; font-size:0.84rem; margin-top:0.2rem;">
                        <strong>Confidence / Uncertainty:</strong> {ev.confidence_note}
                    </div>
                    {adj_html}
                </div>""",
                unsafe_allow_html=True,
            )

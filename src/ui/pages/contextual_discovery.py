"""Page 4: Contextual Evidence Discovery — corroboration, contradictions, leads, and entity graph."""

from __future__ import annotations

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.evidence.correlator import VALID_EVIDENCE_LABELS, ContextualEvidenceEngine
from src.retrieval.retriever import ForensicRetriever
from src.retrieval.vector_store import ForensicVectorStore
from src.ui.styles import doc_badges_html, label_badge_html, render_page_header
from src.utils.config import DEFAULT_TIME_WINDOW_MINUTES


def _render_plotly_graph(edges: list[dict[str, str]]) -> None:
    g = nx.Graph()
    for e in edges[:40]:
        g.add_edge(e["source_id"], e["target_id"], relation=e["relation"], doc=e["source_document"])
    if g.number_of_nodes() == 0:
        st.caption("No graph edges available for the current query.")
        return

    pos = nx.spring_layout(g, seed=42, k=0.75)
    edge_x, edge_y = [], []
    for u, v in g.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1.2, color="#475569"),
        hoverinfo="none",
        mode="lines",
    )

    node_x, node_y, node_text, node_color = [], [], [], []
    for node in g.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        deg = g.degree(node)
        node_text.append(f"{node} (connections: {deg})")
        if node.startswith("P0"):
            node_color.append("#38BDF8")
        elif node.startswith("DEV") or node.startswith("CAM"):
            node_color.append("#FBBF24")
        elif node.startswith("L0") or "sector" in node.lower():
            node_color.append("#34D399")
        else:
            node_color.append("#A5B4FC")

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=[str(n) for n in g.nodes()],
        textposition="top center",
        hovertext=node_text,
        hoverinfo="text",
        marker=dict(size=14, color=node_color, line=dict(width=1.5, color="#0F172A")),
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        showlegend=False,
        margin=dict(l=10, r=10, t=10, b=10),
        height=400,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_contextual_discovery() -> None:
    render_page_header(
        "Contextual Evidence Discovery",
        "Uncovers supporting evidence, potential contradictions, related records, overlooked leads, and evidentiary gaps across the full case file.",
    )

    last_item = st.session_state.get("last_result")
    engine: ContextualEvidenceEngine = st.session_state["evidence_engine"]
    vector_store: ForensicVectorStore = st.session_state["vector_store"]

    default_q = last_item.question if last_item else "Where was Alex Morgan around 9:30 PM?"
    col_q, col_w, col_btn = st.columns([2.6, 1, 0.9])
    with col_q:
        target_q = st.text_input("Analyze contextual evidence for query", value=default_q)
    with col_w:
        win_mins = st.number_input(
            "Time window (± min)",
            min_value=5,
            max_value=120,
            value=int(st.session_state.get("time_window_minutes", DEFAULT_TIME_WINDOW_MINUTES)),
            step=5,
        )
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        run_btn = st.button("Run Discovery", type="primary", use_container_width=True)

    if run_btn or last_item is None or (target_q.strip() and last_item.question != target_q.strip()):
        with st.spinner("Correlating entities, timestamps, and cross-case evidence..."):
            retriever = ForensicRetriever(vector_store)
            hits = retriever.retrieve(target_q.strip(), top_k=6, min_score=0.18, deduplicate_by_doc=True)
            discovery = engine.analyze(target_q.strip(), hits, time_window_minutes=int(win_mins))
    else:
        discovery = last_item.discovery

    # Extracted entities bar
    ents = discovery.extracted_entities
    st.subheader("Extracted Entities & Associated Records")
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        st.markdown(f"**Persons:** {', '.join(ents.persons) or 'None detected'}")
    with e2:
        st.markdown(f"**Devices / Cameras:** {', '.join(ents.devices) or 'None detected'}")
    with e3:
        st.markdown(f"**Locations:** {', '.join(ents.locations) or 'None detected'}")
    with e4:
        others = ents.vehicles + ents.dates_times + ents.evidence_ids
        st.markdown(f"**Vehicles / Times / Items:** {', '.join(others) or 'None detected'}")

    # Label filter
    selected_labels = st.multiselect(
        "Filter by Evidence Label",
        options=list(VALID_EVIDENCE_LABELS),
        default=list(VALID_EVIDENCE_LABELS),
    )

    filtered = [f for f in discovery.findings if f.label in selected_labels]
    if not filtered:
        st.info("No contextual findings match the selected labels.")
    else:
        for finding in filtered:
            st.markdown(
                f"""<div class="fq-card">
                    {label_badge_html(finding.label)}
                    <span style="color:#94A3B8; font-size:0.82rem;">{finding.timestamp_note}</span>
                    <div style="font-size:1.05rem; font-weight:600; color:#F8FAFC; margin-top:0.35rem;">{finding.title}</div>
                    <p style="margin-top:0.35rem; color:#D1D5DB;">{finding.explanation}</p>
                    <div style="font-size:0.86rem; color:#A7F3D0;"><strong>What this establishes:</strong> {finding.establishes}</div>
                    <div style="font-size:0.86rem; color:#FDE68A; margin-top:0.2rem;"><strong>What this does NOT establish:</strong> {finding.does_not_establish}</div>
                    <div style="margin-top:0.5rem;"><strong>Citations:</strong> {doc_badges_html(finding.source_documents)}</div>
                </div>""",
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.subheader("Entity & Evidence Relationship Graph (NetworkX)")
    if discovery.graph_connections:
        g_col, t_col = st.columns([1.2, 1])
        with g_col:
            _render_plotly_graph(discovery.graph_connections)
        with t_col:
            df_edges = pd.DataFrame(discovery.graph_connections)[
                ["source", "relation", "target", "source_document", "confidence"]
            ]
            df_edges.columns = ["Source", "Relation", "Target", "Source Doc", "Caveat / Confidence"]
            st.dataframe(df_edges, use_container_width=True, height=400, hide_index=True)
    else:
        st.info("Enter a query mentioning a person, device, location, or document ID to inspect graph relationships.")

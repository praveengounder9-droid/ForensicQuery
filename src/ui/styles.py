"""Custom dark forensic-intelligence styling and HTML badge helpers."""

from __future__ import annotations

import html
import streamlit as st

FORENSIC_CSS = """
<style>
    .stApp {
        background-color: #0B1120;
        color: #E5E7EB;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid #1E293B;
    }
    .fq-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-left: 4px solid #38BDF8;
        border-radius: 10px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1.2rem;
    }
    .fq-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.01em;
    }
    .fq-subtitle {
        font-size: 0.92rem;
        color: #94A3B8;
        margin-top: 0.3rem;
    }
    .fq-card {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.85rem;
    }
    .fq-kpi {
        background: #111827;
        border: 1px solid #1E293B;
        border-top: 3px solid #38BDF8;
        border-radius: 8px;
        padding: 0.85rem 1rem;
    }
    .fq-kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
    }
    .fq-kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-top: 0.15rem;
    }
    .fq-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        margin-right: 0.35rem;
        margin-bottom: 0.25rem;
    }
    .badge-supporting { background: rgba(16, 185, 129, 0.18); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.45); }
    .badge-contradiction { background: rgba(239, 68, 68, 0.18); color: #F87171; border: 1px solid rgba(239, 68, 68, 0.45); }
    .badge-related { background: rgba(56, 189, 248, 0.18); color: #38BDF8; border: 1px solid rgba(56, 189, 248, 0.45); }
    .badge-lead { background: rgba(245, 158, 11, 0.18); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.45); }
    .badge-insufficient { background: rgba(148, 163, 184, 0.18); color: #CBD5E1; border: 1px solid rgba(148, 163, 184, 0.45); }
    .badge-doc { background: rgba(99, 102, 241, 0.18); color: #A5B4FC; border: 1px solid rgba(99, 102, 241, 0.4); font-family: monospace; }
    .fq-answer-box {
        background: #0F172A;
        border: 1px solid #334155;
        border-left: 4px solid #10B981;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    .fq-abstain-box {
        background: #171520;
        border: 1px solid #475569;
        border-left: 4px solid #F59E0B;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
</style>
"""

LABEL_TO_CLASS = {
    "Supporting Evidence": "badge-supporting",
    "Potential Contradiction": "badge-contradiction",
    "Related Evidence": "badge-related",
    "Possible Lead": "badge-lead",
    "Insufficient Evidence": "badge-insufficient",
}


def inject_styles() -> None:
    st.markdown(FORENSIC_CSS, unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="fq-header">
            <div class="fq-title">{html.escape(title)}</div>
            <div class="fq-subtitle">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def label_badge_html(label: str) -> str:
    css_cls = LABEL_TO_CLASS.get(label, "badge-related")
    return f'<span class="fq-badge {css_cls}">{html.escape(label)}</span>'


def doc_badges_html(doc_ids: list[str]) -> str:
    return " ".join(f'<span class="fq-badge badge-doc">{html.escape(d)}</span>' for d in doc_ids)

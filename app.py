"""ForensicQuery – Ask Questions Across Evidence (Streamlit Application Entry Point)."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="ForensicQuery — Evidence Intelligence",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.ui.pages.ask_query import render_ask_query
from src.ui.pages.contextual_discovery import render_contextual_discovery
from src.ui.pages.dashboard import render_dashboard
from src.ui.pages.documents import render_case_documents
from src.ui.pages.evaluation_view import render_evaluation_view
from src.ui.pages.timeline_view import render_timeline_view
from src.ui.state import initialize_workspace_state
from src.ui.styles import inject_styles
from src.utils.config import (
    AVAILABLE_GEMINI_MODELS,
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_TIME_WINDOW_MINUTES,
    DEFAULT_TOP_K,
    get_secret_status,
)

PAGES = [
    "Dashboard",
    "Case Documents",
    "Ask ForensicQuery",
    "Contextual Evidence Discovery",
    "Timeline",
    "Evaluation",
]


def main() -> None:
    inject_styles()
    initialize_workspace_state()

    with st.sidebar:
        st.markdown("## 🔍 ForensicQuery")
        st.caption("FOR06 — Evidence RAG & Contextual Intelligence")

        current_page = st.session_state.get("active_page", "Dashboard")
        if current_page not in PAGES:
            current_page = "Dashboard"
        selected_page = st.radio(
            "Workspace Navigation",
            options=PAGES,
            index=PAGES.index(current_page),
        )
        st.session_state["active_page"] = selected_page

        st.markdown("---")
        st.markdown("### Configuration")

        model_choice = st.selectbox(
            "Gemini Model",
            options=AVAILABLE_GEMINI_MODELS,
            index=AVAILABLE_GEMINI_MODELS.index(st.session_state["gemini_model"])
            if st.session_state["gemini_model"] in AVAILABLE_GEMINI_MODELS
            else 0,
        )
        custom_model = st.text_input("Or custom model ID", value="", placeholder="e.g. gemini-3.5-flash")
        st.session_state["gemini_model"] = custom_model.strip() or model_choice

        st.session_state["top_k"] = st.slider(
            "Top-K Retrieved Passages",
            min_value=2,
            max_value=12,
            value=int(st.session_state.get("top_k", DEFAULT_TOP_K)),
        )
        st.session_state["min_similarity"] = st.slider(
            "Minimum Relevance Threshold",
            min_value=0.05,
            max_value=0.60,
            value=float(st.session_state.get("min_similarity", DEFAULT_MIN_SIMILARITY)),
            step=0.01,
        )
        st.session_state["time_window_minutes"] = st.slider(
            "Correlation Time Window (± min)",
            min_value=10,
            max_value=90,
            value=int(st.session_state.get("time_window_minutes", DEFAULT_TIME_WINDOW_MINUTES)),
            step=5,
        )

        st.markdown("---")
        secret_status = get_secret_status()
        if secret_status.configured:
            st.success("Gemini API Key: Configured")
        else:
            st.warning("Gemini API Key: Missing")

        used = st.session_state.get("llm_calls_count", 0)
        cap = st.session_state.get("max_llm_calls", 30)
        st.caption(f"Session LLM Calls: {used} / {cap}")
        st.caption("Synthetic Fictional Case FQ-2026-001")

    page_map = {
        "Dashboard": render_dashboard,
        "Case Documents": render_case_documents,
        "Ask ForensicQuery": render_ask_query,
        "Contextual Evidence Discovery": render_contextual_discovery,
        "Timeline": render_timeline_view,
        "Evaluation": render_evaluation_view,
    }
    page_map[selected_page]()


if __name__ == "__main__":
    main()

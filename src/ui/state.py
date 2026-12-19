"""Cached resources, vector-store initialization, and Streamlit session state helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import streamlit as st

from src.evidence.correlator import ContextualDiscoveryResult, ContextualEvidenceEngine
from src.evidence.structured_store import StructuredEvidenceStore
from src.ingestion.loader import ForensicDocument, IngestionReport, load_case_documents
from src.rag.gemini_client import GeminiClient
from src.rag.generator import ForensicRAGGenerator, GroundedAnswer
from src.retrieval.embedder import EmbeddingModel
from src.retrieval.retriever import ForensicRetriever
from src.retrieval.vector_store import ForensicVectorStore
from src.utils.config import (
    DEFAULT_CASE_ID,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_SESSION_MAX_LLM_CALLS,
    DEFAULT_TIME_WINDOW_MINUTES,
    DEFAULT_TOP_K,
    ensure_runtime_dirs,
)


@dataclass
class QueryHistoryItem:
    question: str
    answer: GroundedAnswer
    discovery: ContextualDiscoveryResult


@st.cache_resource(show_spinner=False)
def get_cached_embedder() -> EmbeddingModel:
    return EmbeddingModel(lazy=True)


@st.cache_resource(show_spinner=False)
def get_cached_structured_store() -> StructuredEvidenceStore:
    return StructuredEvidenceStore()


def initialize_workspace_state(force_reload: bool = False) -> None:
    """Initialize corpus, FAISS index, contextual engine, and session settings once."""
    ensure_runtime_dirs()

    if force_reload or "ingestion_report" not in st.session_state:
        report: IngestionReport = load_case_documents(include_uploads=True)
        embedder = get_cached_embedder()
        vector_store = ForensicVectorStore(embedder=embedder)
        if vector_store.exists_on_disk():
            status, count = vector_store.load_or_build(report.documents)
        else:
            with st.spinner("Initializing forensic FAISS index for first-time startup..."):
                status, count = vector_store.load_or_build(report.documents)
        st.session_state["ingestion_report"] = report
        st.session_state["vector_store"] = vector_store
        st.session_state["index_status_msg"] = f"Index {status} ({len(vector_store.chunks)} chunks across {len(report.documents)} documents)"
        st.session_state["evidence_engine"] = ContextualEvidenceEngine(
            store=get_cached_structured_store(),
            documents=report.documents,
        )

    st.session_state.setdefault("active_page", "Dashboard")
    st.session_state.setdefault("selected_case_id", DEFAULT_CASE_ID)
    st.session_state.setdefault("gemini_model", DEFAULT_GEMINI_MODEL)
    st.session_state.setdefault("top_k", DEFAULT_TOP_K)
    st.session_state.setdefault("min_similarity", DEFAULT_MIN_SIMILARITY)
    st.session_state.setdefault("time_window_minutes", DEFAULT_TIME_WINDOW_MINUTES)
    st.session_state.setdefault("query_history", [])
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("llm_calls_count", 0)
    st.session_state.setdefault("max_llm_calls", DEFAULT_SESSION_MAX_LLM_CALLS)


def rebuild_vector_index() -> str:
    """Reload all documents from disk and rebuild the FAISS index from scratch."""
    report = load_case_documents(include_uploads=True)
    embedder = get_cached_embedder()
    vector_store = ForensicVectorStore(embedder=embedder)
    chunk_count = vector_store.build_from_documents(report.documents)
    st.session_state["ingestion_report"] = report
    st.session_state["vector_store"] = vector_store
    st.session_state["evidence_engine"] = ContextualEvidenceEngine(
        store=get_cached_structured_store(),
        documents=report.documents,
    )
    msg = f"Rebuilt FAISS index: {chunk_count} chunks from {len(report.documents)} documents."
    st.session_state["index_status_msg"] = msg
    return msg


def add_new_documents_to_index() -> tuple[int, str]:
    """Incrementally index newly uploaded documents without full rebuild when possible."""
    report = load_case_documents(include_uploads=True)
    vector_store: ForensicVectorStore = st.session_state["vector_store"]
    added_chunks = vector_store.add_documents(report.documents)
    st.session_state["ingestion_report"] = report
    st.session_state["evidence_engine"] = ContextualEvidenceEngine(
        store=get_cached_structured_store(),
        documents=report.documents,
    )
    msg = (
        f"Added {added_chunks} new chunk(s) to existing FAISS index."
        if added_chunks > 0
        else "No new non-duplicate chunks to add."
    )
    st.session_state["index_status_msg"] = msg
    return added_chunks, msg


def run_forensic_query(
    question: str,
    category_filters: Optional[List[str]] = None,
) -> QueryHistoryItem:
    """Execute hybrid retrieval, Gemini grounded generation, and contextual evidence discovery."""
    vector_store: ForensicVectorStore = st.session_state["vector_store"]
    evidence_engine: ContextualEvidenceEngine = st.session_state["evidence_engine"]
    retriever = ForensicRetriever(vector_store)

    top_k = int(st.session_state.get("top_k", DEFAULT_TOP_K))
    min_sim = float(st.session_state.get("min_similarity", DEFAULT_MIN_SIMILARITY))
    time_win = int(st.session_state.get("time_window_minutes", DEFAULT_TIME_WINDOW_MINUTES))
    model_name = str(st.session_state.get("gemini_model", DEFAULT_GEMINI_MODEL))

    retrieved = retriever.retrieve(
        query=question,
        top_k=top_k,
        min_score=min_sim,
        document_types=category_filters or None,
        deduplicate_by_doc=True,
    )

    discovery = evidence_engine.analyze(
        question=question,
        retrieved_chunks=retrieved,
        time_window_minutes=time_win,
    )

    # Provide structured entity/caveat summary to Gemini as extra grounded context
    extra_lines: List[str] = []
    for finding in discovery.findings[:6]:
        extra_lines.append(
            f"- [{finding.label}] {finding.title} (Sources: {', '.join(finding.source_documents)}): "
            f"{finding.establishes} Caveat: {finding.does_not_establish}"
        )
    extra_ctx = "\n".join(extra_lines)

    calls_used = int(st.session_state.get("llm_calls_count", 0))
    max_calls = int(st.session_state.get("max_llm_calls", DEFAULT_SESSION_MAX_LLM_CALLS))

    if calls_used >= max_calls:
        answer = GroundedAnswer(
            question=question,
            answer="",
            abstained=False,
            model_used=model_name,
            retrieved_chunks=retrieved,
            error=f"Session demo quota limit reached ({max_calls} Gemini calls). Retrieval and contextual analysis remain active below.",
            api_called=False,
        )
    else:
        generator = ForensicRAGGenerator(client=GeminiClient(model_name=model_name))
        answer = generator.generate_answer(
            question=question,
            retrieved_chunks=retrieved,
            extra_context=extra_ctx,
            abstention_score_threshold=min_sim,
        )
        if answer.api_called:
            st.session_state["llm_calls_count"] = calls_used + 1

    item = QueryHistoryItem(question=question, answer=answer, discovery=discovery)
    st.session_state["last_result"] = item
    history: List[QueryHistoryItem] = st.session_state.get("query_history", [])
    history.insert(0, item)
    st.session_state["query_history"] = history[:15]
    return item


def get_documents_by_id() -> Dict[str, ForensicDocument]:
    report: IngestionReport = st.session_state["ingestion_report"]
    return {d.document_id: d for d in report.documents}

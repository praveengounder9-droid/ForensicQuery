"""Page 2: Case Documents explorer, file upload validation, and FAISS index management."""

from __future__ import annotations

from collections import defaultdict

import streamlit as st

from src.ingestion.loader import IngestionReport, save_uploaded_file
from src.retrieval.vector_store import ForensicVectorStore
from src.ui.state import add_new_documents_to_index, rebuild_vector_index
from src.ui.styles import render_page_header


def render_case_documents() -> None:
    render_page_header(
        "Case Documents & Evidence Indexing",
        "Inspect indexed case documents by category, upload additional PDF/TXT/DOCX records, and manage the FAISS index.",
    )

    report: IngestionReport = st.session_state["ingestion_report"]
    vector_store: ForensicVectorStore = st.session_state["vector_store"]

    top_left, top_right = st.columns([1.4, 1])
    with top_left:
        st.info(
            f"**Index Status:** {st.session_state.get('index_status_msg', 'Ready')}  \n"
            f"**Deduplication Rule:** Uses authoritative TXT copies for built-in case documents so matching PDFs are not duplicated."
        )
    with top_right:
        if st.button("Rebuild Full FAISS Index", use_container_width=True):
            with st.spinner("Rebuilding FAISS index from all case and uploaded documents..."):
                msg = rebuild_vector_index()
            st.success(msg)
            st.rerun()

    if report.errors:
        with st.expander(f"Ingestion warnings ({len(report.errors)})", expanded=False):
            for err in report.errors:
                st.warning(err)

    st.subheader("Upload Additional Case Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, or DOCX evidence documents",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("Validate & Add Uploaded Documents to Index", type="primary"):
        progress = st.progress(0)
        saved_names: list[str] = []
        failed_msgs: list[str] = []
        total = len(uploaded_files)
        for i, up in enumerate(uploaded_files, start=1):
            dest, err = save_uploaded_file(up.name, up.getvalue())
            if err:
                failed_msgs.append(err)
            elif dest is not None:
                saved_names.append(dest.name)
            progress.progress(i / total)

        for msg in failed_msgs:
            st.error(msg)
        if saved_names:
            with st.spinner("Embedding and indexing newly uploaded documents..."):
                added_chunks, status_msg = add_new_documents_to_index()
            st.success(f"Validated {len(saved_names)} file(s): {', '.join(saved_names)}. {status_msg}")
            if added_chunks == 0:
                st.info("Duplicate content detected; skipped re-indexing identical document text.")
            st.rerun()

    st.subheader(f"Indexed Documents ({len(report.documents)})")
    grouped = defaultdict(list)
    for doc in report.documents:
        grouped[doc.document_type].append(doc)

    search_filter = st.text_input("Filter documents by ID, title, or keyword", placeholder="e.g. CCTV-003 or Green Street")

    for category in sorted(grouped.keys()):
        docs_in_cat = grouped[category]
        if search_filter.strip():
            q = search_filter.strip().lower()
            docs_in_cat = [
                d for d in docs_in_cat
                if q in d.document_id.lower() or q in d.title.lower() or q in d.text.lower()
            ]
        if not docs_in_cat:
            continue

        cat_label = category.replace("_", " ").title()
        with st.expander(f"{cat_label} ({len(docs_in_cat)})", expanded=(category == "police_report")):
            for doc in docs_in_cat:
                badge = "Uploaded" if doc.is_uploaded else "Case Corpus"
                st.markdown(
                    f"**`{doc.document_id}`** — {doc.title}  "
                    f"(`{doc.source_format.upper()}` | `{doc.date}` | `{doc.metadata.get('filename', doc.relative_path)}` | {badge})"
                )
                with st.expander(f"View text: {doc.document_id}", expanded=False):
                    st.code(doc.text, language="text")

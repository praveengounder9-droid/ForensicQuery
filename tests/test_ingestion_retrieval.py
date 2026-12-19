"""Tests for Phase 2: Document ingestion, chunking, embeddings, and FAISS retrieval."""

from __future__ import annotations

from pathlib import Path

import pytest
from docx import Document as DocxDocument

from src.ingestion.chunker import chunk_documents
from src.ingestion.loader import (
    load_case_documents,
    load_single_file,
    save_uploaded_file,
)
from src.retrieval.embedder import EmbeddingModel
from src.retrieval.retriever import ForensicRetriever
from src.retrieval.vector_store import ForensicVectorStore
from src.utils.config import DATASET_DIR


@pytest.fixture(scope="module")
def shared_embedder() -> EmbeddingModel:
    return EmbeddingModel()


def test_load_case_documents_avoids_pdf_duplicates(tmp_path: Path) -> None:
    report = load_case_documents(
        dataset_dir=DATASET_DIR,
        uploads_dir=tmp_path / "uploads",
        include_uploads=True,
    )
    assert not report.errors, f"Unexpected ingestion errors: {report.errors}"
    assert len(report.documents) == 30
    assert all(doc.source_format == "txt" for doc in report.documents)
    doc_ids = {doc.document_id for doc in report.documents}
    assert {"PR-001", "WS-002", "CCTV-003", "MOB-001", "CDR-001", "FR-003"}.issubset(doc_ids)


def test_upload_txt_pdf_and_docx_and_deduplicate(tmp_path: Path) -> None:
    uploads = tmp_path / "uploads"

    # 1. Valid TXT upload
    txt_path, err = save_uploaded_file("ADD-001.txt", b"Document ID: ADD-001\nWitness saw blue car.", uploads)
    assert err is None and txt_path is not None

    # 2. Valid DOCX upload
    docx_src = tmp_path / "ADD-002.docx"
    d = DocxDocument()
    d.add_paragraph("Document ID: ADD-002")
    d.add_paragraph("Forensic lab addendum note.")
    d.save(str(docx_src))
    docx_path, err = save_uploaded_file("ADD-002.docx", docx_src.read_bytes(), uploads)
    assert err is None and docx_path is not None

    # 3. Valid PDF upload via PyMuPDF
    import pymupdf

    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page()
    page.insert_text((72, 72), "Document ID: ADD-003\nSupplemental PDF log.")
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()
    pdf_path, err = save_uploaded_file("ADD-003.pdf", pdf_bytes, uploads)
    assert err is None and pdf_path is not None

    # 4. Invalid extension rejected
    bad_path, err = save_uploaded_file("malware.exe", b"nope", uploads)
    assert bad_path is None and err is not None

    # 5. Duplicate content rejected during corpus load
    save_uploaded_file("ADD-001-copy.txt", b"Document ID: ADD-001\nWitness saw blue car.", uploads)
    report = load_case_documents(dataset_dir=DATASET_DIR, uploads_dir=uploads, include_uploads=True)
    assert len(report.documents) == 33
    assert len(report.skipped_duplicates) >= 1


def test_chunk_embed_faiss_save_reload_and_retrieve(tmp_path: Path, shared_embedder: EmbeddingModel) -> None:
    report = load_case_documents(dataset_dir=DATASET_DIR, uploads_dir=tmp_path / "empty_uploads")
    chunks = chunk_documents(report.documents)
    assert len(chunks) >= 30
    assert all(c.document_id and c.case_id == "FQ-2026-001" for c in chunks)

    store_dir = tmp_path / "vector_store"
    store = ForensicVectorStore(embedder=shared_embedder, store_dir=store_dir)
    action, count = store.load_or_build(report.documents)
    assert action == "built"
    assert count == len(chunks)
    assert store.exists_on_disk()

    # Reload from disk without rebuilding
    reloaded = ForensicVectorStore(embedder=shared_embedder, store_dir=store_dir)
    action2, count2 = reloaded.load_or_build(report.documents)
    assert action2 == "loaded"
    assert count2 == len(chunks)

    # Incremental addition of a new document
    extra_file = tmp_path / "ADD-099.txt"
    extra_file.write_text(
        "Document ID: ADD-099\nDocument Type: Forensic Report\n"
        "Title: Umbrella fiber inspection\nDocument Date: 2026-10-19\n"
        "No matching fibers were found near the North Bridge bus stop.",
        encoding="utf-8",
    )
    extra_doc = load_single_file(extra_file, is_uploaded=True)
    added_chunks = reloaded.add_documents([extra_doc])
    assert added_chunks >= 1

    retriever = ForensicRetriever(reloaded)
    hits = retriever.retrieve("What was the duration of CALL-001?", top_k=5)
    assert any(h.document_id == "CDR-001" for h in hits)

    filtered_hits = retriever.retrieve(
        "Green Street observation",
        top_k=5,
        document_types=["cctv_log"],
    )
    assert filtered_hits
    assert all(h.document_type == "cctv_log" for h in filtered_hits)

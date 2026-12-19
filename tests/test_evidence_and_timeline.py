"""Tests for Phase 4: Entity extraction, graph, contradiction detection, and timeline."""

from __future__ import annotations

from src.evidence.correlator import VALID_EVIDENCE_LABELS, ContextualEvidenceEngine
from src.evidence.entity_extractor import ForensicEntityExtractor
from src.evidence.structured_store import StructuredEvidenceStore
from src.evidence.timeline import build_case_timeline, normalize_timestamp
from src.ingestion.loader import load_case_documents
from src.retrieval.retriever import RetrievedChunk
from src.ingestion.chunker import chunk_documents


def test_timestamp_normalization_handles_12h_and_24h() -> None:
    dt_24 = normalize_timestamp("2026-10-13 21:30")
    dt_12 = normalize_timestamp("9:30 PM")
    assert dt_24 is not None and dt_12 is not None
    assert dt_24 == dt_12


def test_entity_extraction_and_timeline_uncertainties() -> None:
    report = load_case_documents(include_uploads=False)
    store = StructuredEvidenceStore()
    extractor = ForensicEntityExtractor(store)

    ents = extractor.extract("Where was Alex Morgan near Green Street with DEV-01 at 9:30 PM?")
    assert "Alex Morgan" in ents.persons
    assert "Green Street" in ents.locations
    assert "DEV-01" in ents.devices

    timeline = build_case_timeline(store=store, documents=report.documents)
    assert len(timeline) >= 10
    # Ensure chronological sorting
    assert timeline == sorted(timeline, key=lambda e: (e.normalized_dt, e.source_document))
    # Verify CAM-03 clock drift and WS-004 conflict are preserved
    cam3 = [e for e in timeline if e.source_document == "CCTV-003"]
    assert cam3 and "4 min fast" in cam3[0].adjusted_note
    ws4 = [e for e in timeline if e.source_document == "WS-004"]
    assert ws4 and ws4[0].has_conflict


def test_contextual_discovery_surfaces_contradictions_corroboration_and_leads() -> None:
    report = load_case_documents(include_uploads=False)
    store = StructuredEvidenceStore()
    engine = ContextualEvidenceEngine(store=store, documents=report.documents)

    # Simulate retrieval of MOB-001 only; contextual discovery must still uncover WS-004, CCTV-003, CDR-001, etc.
    chunks = chunk_documents([d for d in report.documents if d.document_id == "MOB-001"])
    mock_hits = [
        RetrievedChunk(
            chunk=chunks[0],
            semantic_score=0.75,
            lexical_bonus=0.1,
            score=0.85,
            match_reason="test",
        )
    ]

    result = engine.analyze("Where was Alex Morgan around 9:30 PM?", mock_hits)
    labels_present = {f.label for f in result.findings}
    assert labels_present.issubset(set(VALID_EVIDENCE_LABELS))
    assert "Potential Contradiction" in labels_present
    assert "Supporting Evidence" in labels_present
    assert "Related Evidence" in labels_present
    assert "Possible Lead" in labels_present
    assert "Insufficient Evidence" in labels_present

    all_cited_docs = {doc for f in result.findings for doc in f.source_documents}
    assert {"WS-004", "CCTV-003", "CDR-001", "MOB-002"}.issubset(all_cited_docs)
    assert len(result.graph_connections) > 0

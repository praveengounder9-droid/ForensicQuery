"""Tests for Phase 6: Evaluation across train and validation splits."""

from __future__ import annotations

from pathlib import Path

from src.evaluation.evaluator import ForensicEvaluator, load_split_questions
from src.evidence.correlator import ContextualEvidenceEngine
from src.evidence.structured_store import StructuredEvidenceStore
from src.ingestion.loader import load_case_documents
from src.retrieval.embedder import EmbeddingModel
from src.retrieval.retriever import ForensicRetriever
from src.retrieval.vector_store import ForensicVectorStore


def test_split_counts_and_retrieval_evaluation(tmp_path: Path) -> None:
    train_q = load_split_questions("train")
    val_q = load_split_questions("validation")
    test_q = load_split_questions("test")
    assert len(train_q) == 27
    assert len(val_q) == 8
    assert len(test_q) == 5

    report = load_case_documents(include_uploads=False)
    embedder = EmbeddingModel()
    store = ForensicVectorStore(embedder=embedder, store_dir=tmp_path / "vs")
    store.build_from_documents(report.documents)

    retriever = ForensicRetriever(store)
    evidence_engine = ContextualEvidenceEngine(StructuredEvidenceStore(), report.documents)
    evaluator = ForensicEvaluator(retriever=retriever, evidence_engine=evidence_engine)

    # Evaluate on validation split (never tuning on test)
    val_report = evaluator.evaluate_split("validation", top_k=6, run_llm=False)
    assert val_report.num_questions == 8
    assert val_report.retrieval_doc_recall > 0.70
    assert val_report.retrieval_hit_rate >= 0.85
    assert val_report.contradiction_detection_rate == 1.0

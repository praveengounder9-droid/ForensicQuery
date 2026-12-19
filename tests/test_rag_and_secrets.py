"""Tests for Phase 3: Secure secret resolution and grounded RAG generation."""

from __future__ import annotations

from src.ingestion.chunker import DocumentChunk
from src.rag.gemini_client import GeminiClient, GeminiResponse
from src.rag.generator import ForensicRAGGenerator
from src.retrieval.retriever import RetrievedChunk
from src.utils.config import get_secret_status


class _FakeGeminiClient(GeminiClient):
    def __init__(self, reply: GeminiResponse) -> None:
        super().__init__(model_name="gemini-2.5-flash", api_key="fake-test-key")
        self._reply = reply

    def generate(self, prompt: str, system_instruction: str, **kwargs) -> GeminiResponse:
        return self._reply


def _sample_chunk(doc_id: str = "MOB-001", text: str = "Broad cell-sector estimate at 9:30 PM.") -> RetrievedChunk:
    chunk = DocumentChunk(
        chunk_id=f"{doc_id}::chunk_0",
        document_id=doc_id,
        case_id="FQ-2026-001",
        document_type="mobile_record",
        title="Network extract",
        date="2026-10-13",
        relative_path=f"documents/mobile_records/{doc_id}.txt",
        chunk_index=0,
        total_chunks=1,
        page=1,
        text=text,
        embed_text=text,
    )
    return RetrievedChunk(
        chunk=chunk,
        semantic_score=0.72,
        lexical_bonus=0.1,
        score=0.82,
        match_reason="semantic similarity",
    )


def test_secret_status_never_exposes_key_value() -> None:
    status = get_secret_status()
    assert isinstance(status.configured, bool)
    assert "AIza" not in status.message


def test_generator_abstains_immediately_when_no_evidence_meets_threshold() -> None:
    client = _FakeGeminiClient(GeminiResponse(ok=True, text="unused", model="gemini-2.5-flash"))
    gen = ForensicRAGGenerator(client=client)
    out = gen.generate_answer("What is Alex's blood type?", retrieved_chunks=[])
    assert out.abstained is True
    assert out.api_called is False
    assert "Insufficient evidence" in out.answer


def test_generator_verifies_citations_and_flags_unverified_ids() -> None:
    payload = (
        '{"abstained": false, '
        '"answer": "DEV-01 logged a broad cell-sector event near Green Street at 9:30 PM [MOB-001]. '
        'Unverified doc [FAKE-999].", '
        '"cited_document_ids": ["MOB-001", "FAKE-999"], '
        '"limitations": ["Not GPS; does not prove physical possession."]}'
    )
    client = _FakeGeminiClient(GeminiResponse(ok=True, text=payload, model="gemini-2.5-flash"))
    gen = ForensicRAGGenerator(client=client)
    out = gen.generate_answer("Where was DEV-01 at 9:30 PM?", [_sample_chunk()])
    assert out.abstained is False
    assert [c.document_id for c in out.verified_citations] == ["MOB-001"]
    assert out.unverified_citations == ["FAKE-999"]
    assert out.limitations == ["Not GPS; does not prove physical possession."]


def test_generator_handles_api_error_without_fabricating_answer() -> None:
    client = _FakeGeminiClient(
        GeminiResponse(ok=False, text="", model="gemini-2.5-flash", error="Gemini API quota exceeded.")
    )
    gen = ForensicRAGGenerator(client=client)
    out = gen.generate_answer("Where was DEV-01?", [_sample_chunk()])
    assert out.error is not None
    assert out.answer == ""

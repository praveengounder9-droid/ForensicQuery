"""Evidence-grounded RAG answer generation with strict abstention and citation verification."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.rag.gemini_client import GeminiClient
from src.retrieval.retriever import RetrievedChunk
from src.utils.config import DEFAULT_GEMINI_MODEL

SYSTEM_INSTRUCTION = """You are ForensicQuery, an evidence-grounded forensic analysis assistant.
Follow these strict rules without exception:
1. Answer ONLY using the provided evidence passages and structured context. Never invent facts, names, times, locations, or events.
2. Cite supporting Document IDs inline in square brackets, e.g., [PR-001], [MOB-001].
3. Preserve every stated uncertainty, clock discrepancy, and limitation (for example: broad cell-sector estimate is not GPS; device registration does not prove physical possession; CCTV identity is unconfirmed; CAM-03 may be ~4 minutes fast; witness estimates may be off by 10-15 minutes).
4. Never infer guilt, accuse any person, or present an inference as a confirmed fact.
5. If the retrieved evidence does NOT answer the question, or asks for unavailable proof (such as exact GPS coordinates, call audio/content, DNA comparison results, conclusive identity from unconfirmed CCTV, or proof of a crime), set "abstained": true and clearly state what is missing or unconfirmed while citing the relevant limitation documents.
6. Return valid JSON ONLY with keys:
   - "abstained": boolean
   - "answer": string (concise, objective, citing [DOC-ID]s)
   - "cited_document_ids": list of strings (Document IDs actually relied on)
   - "limitations": list of strings (key uncertainties or missing records)
"""

DOC_REF_RE = re.compile(r"\b(?:PR|WS|CCTV|MOB|CDR|INT|MSG|FR|ADD)-\d{3}\b", re.IGNORECASE)


@dataclass
class VerifiedCitation:
    """Verified link between a cited Document ID and its retrieved evidence passage."""

    document_id: str
    title: str
    document_type: str
    date: str
    score: float
    excerpt: str


@dataclass
class GroundedAnswer:
    """Structured RAG response with verified citations and abstention status."""

    question: str
    answer: str
    abstained: bool
    model_used: str
    verified_citations: List[VerifiedCitation] = field(default_factory=list)
    unverified_citations: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)
    error: Optional[str] = None
    api_called: bool = False


def _build_evidence_context(chunks: List[RetrievedChunk], extra_context: str = "") -> str:
    sections: List[str] = []
    for idx, item in enumerate(chunks, start=1):
        c = item.chunk
        sections.append(
            f"[Evidence {idx}] Document ID: {c.document_id} | Type: {c.document_type} | "
            f"Title: {c.title} | Date: {c.date} | Relevance: {item.score:.3f}\n"
            f"{c.text}"
        )
    if extra_context.strip():
        sections.append(f"[Structured Case Context]\n{extra_context.strip()}")
    return "\n\n---\n\n".join(sections)


def _parse_json_response(raw_text: str) -> Optional[dict]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                return None
    return None


class ForensicRAGGenerator:
    """Generates evidence-grounded answers and verifies citations against retrieved sources."""

    def __init__(
        self,
        client: Optional[GeminiClient] = None,
        model_name: str = DEFAULT_GEMINI_MODEL,
    ) -> None:
        self.client = client or GeminiClient(model_name=model_name)

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: List[RetrievedChunk],
        extra_context: str = "",
        abstention_score_threshold: float = 0.25,
    ) -> GroundedAnswer:
        """Produce a grounded answer or abstain safely if evidence is missing/weak."""
        if not retrieved_chunks or max(c.score for c in retrieved_chunks) < abstention_score_threshold:
            return GroundedAnswer(
                question=question,
                answer=(
                    "Insufficient evidence: No retrieved case documents meet the relevance threshold "
                    "to answer this question reliably. Please broaden your query or upload relevant records."
                ),
                abstained=True,
                model_used=self.client.model_name,
                limitations=["No sufficiently relevant evidence passages were retrieved."],
                retrieved_chunks=retrieved_chunks,
                api_called=False,
            )

        context_block = _build_evidence_context(retrieved_chunks, extra_context=extra_context)
        prompt = (
            f"Question:\n{question.strip()}\n\n"
            f"Retrieved Evidence Passages:\n{context_block}\n\n"
            "Provide a concise, evidence-grounded JSON response following all forensic rules."
        )

        response = self.client.generate(
            prompt=prompt,
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.1,
            max_output_tokens=900,
            response_mime_type="application/json",
        )

        if not response.ok:
            return GroundedAnswer(
                question=question,
                answer="",
                abstained=False,
                model_used=response.model,
                retrieved_chunks=retrieved_chunks,
                error=response.error or "Failed to generate answer from Gemini.",
                api_called=True,
            )

        parsed = _parse_json_response(response.text)
        if parsed:
            answer_text = str(parsed.get("answer", "")).strip() or response.text
            abstained = bool(parsed.get("abstained", False))
            raw_cited = [str(x).strip().upper() for x in parsed.get("cited_document_ids", []) if str(x).strip()]
            limitations = [str(x).strip() for x in parsed.get("limitations", []) if str(x).strip()]
        else:
            answer_text = response.text
            lower = answer_text.lower()
            abstained = any(
                phrase in lower
                for phrase in (
                    "insufficient evidence",
                    "not available",
                    "does not establish",
                    "cannot be established",
                    "not supplied",
                    "no dna",
                    "unconfirmed",
                )
            )
            raw_cited = []
            limitations = []

        # Also harvest inline [DOC-ID] references from the answer text
        inline_ids = [m.upper() for m in DOC_REF_RE.findall(answer_text)]
        ordered_ids: List[str] = []
        for doc_id in raw_cited + inline_ids:
            if doc_id not in ordered_ids:
                ordered_ids.append(doc_id)

        retrieved_by_id: Dict[str, RetrievedChunk] = {}
        for item in retrieved_chunks:
            if item.document_id.upper() not in retrieved_by_id:
                retrieved_by_id[item.document_id.upper()] = item

        verified: List[VerifiedCitation] = []
        unverified: List[str] = []
        for doc_id in ordered_ids:
            hit = retrieved_by_id.get(doc_id)
            if hit:
                verified.append(
                    VerifiedCitation(
                        document_id=hit.document_id,
                        title=hit.title,
                        document_type=hit.document_type,
                        date=hit.date,
                        score=hit.score,
                        excerpt=hit.text,
                    )
                )
            else:
                unverified.append(doc_id)

        # If LLM didn't explicitly cite IDs in JSON/inline despite grounding, attach top retrieved docs as context?
        # Keep verified_citations strictly to actual cited docs so citation precision is honest.
        return GroundedAnswer(
            question=question,
            answer=answer_text,
            abstained=abstained,
            model_used=response.model,
            verified_citations=verified,
            unverified_citations=unverified,
            limitations=limitations,
            retrieved_chunks=retrieved_chunks,
            api_called=True,
        )

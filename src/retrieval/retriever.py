"""High-level retrieval with metadata filtering, hybrid ID/lexical boost, and deduplication."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from src.ingestion.chunker import DocumentChunk
from src.retrieval.vector_store import ForensicVectorStore
from src.utils.config import DEFAULT_MIN_SIMILARITY, DEFAULT_TOP_K

DOC_ID_PATTERN = re.compile(
    r"\b(?:PR|WS|CCTV|MOB|CDR|INT|MSG|FR|EV|DEV|CAM|CALL|NET|EVT|L|P)-?\d{1,3}\b",
    re.IGNORECASE,
)

STOPWORDS = {
    "the", "a", "an", "and", "or", "is", "was", "were", "are", "be", "been",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "did", "do", "does", "can", "could", "would", "should", "in", "on", "at",
    "to", "for", "of", "from", "by", "with", "about", "around", "near", "this",
    "that", "these", "those", "there", "it", "its", "as", "into", "between",
}


@dataclass
class RetrievedChunk:
    """A retrieved evidence passage with dense, lexical, and combined relevance scores."""

    chunk: DocumentChunk
    semantic_score: float
    lexical_bonus: float
    score: float
    match_reason: str

    @property
    def document_id(self) -> str:
        return self.chunk.document_id

    @property
    def document_type(self) -> str:
        return self.chunk.document_type

    @property
    def title(self) -> str:
        return self.chunk.title

    @property
    def date(self) -> str:
        return self.chunk.date

    @property
    def text(self) -> str:
        return self.chunk.text


def _extract_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9-]+", text.lower())
    return {t for t in tokens if len(t) > 2 and t not in STOPWORDS}


class ForensicRetriever:
    """Retrieves deduplicated, metadata-filtered, relevance-scored evidence chunks."""

    def __init__(self, vector_store: ForensicVectorStore) -> None:
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SIMILARITY,
        document_types: Optional[Sequence[str]] = None,
        document_ids: Optional[Sequence[str]] = None,
        date_filter: Optional[str] = None,
        deduplicate_by_doc: bool = False,
    ) -> List[RetrievedChunk]:
        """Retrieve relevant evidence passages with optional metadata filters and hybrid scoring."""
        if not query or not query.strip() or not self.vector_store.chunks:
            return []

        query_vec = self.vector_store.embedder.encode_query(query.strip())
        # Fetch full pool (or large candidate set) so metadata filters & lexical boosts do not miss IDs
        pool_k = max(top_k * 5, len(self.vector_store.chunks))
        raw_hits = self.vector_store.search(query_vec, top_k=pool_k)

        allowed_types = {t.lower() for t in document_types} if document_types else None
        allowed_ids = {d.upper() for d in document_ids} if document_ids else None
        query_ids = {m.upper() for m in DOC_ID_PATTERN.findall(query)}
        query_keywords = _extract_keywords(query)

        scored: List[RetrievedChunk] = []
        seen_chunk_ids: set[str] = set()
        seen_texts: set[str] = set()

        for chunk, sem_score in raw_hits:
            if chunk.chunk_id in seen_chunk_ids:
                continue
            norm_text = re.sub(r"\s+", " ", chunk.text.strip().lower())
            if norm_text in seen_texts:
                continue

            if allowed_types and chunk.document_type.lower() not in allowed_types:
                continue
            if allowed_ids and chunk.document_id.upper() not in allowed_ids:
                continue
            if date_filter and date_filter.strip() and date_filter.strip() != chunk.date:
                continue

            # Hybrid lexical/ID boost for exact forensic identifiers & key terms
            chunk_upper = chunk.embed_text.upper()
            id_hits = [qid for qid in query_ids if qid in chunk_upper or qid == chunk.document_id.upper()]
            chunk_keywords = _extract_keywords(chunk.embed_text)
            kw_overlap = (
                len(query_keywords & chunk_keywords) / max(1, len(query_keywords))
                if query_keywords
                else 0.0
            )

            bonus = 0.0
            reasons: List[str] = []
            if chunk.document_id.upper() in query_ids:
                bonus += 0.25
                reasons.append(f"exact document ID ({chunk.document_id})")
            elif id_hits:
                bonus += 0.16
                reasons.append(f"identifier match ({', '.join(sorted(id_hits))})")
            if kw_overlap > 0:
                bonus += 0.12 * kw_overlap
                reasons.append("keyword overlap")

            combined = min(1.0, float(sem_score) + bonus)
            if combined < min_score and not id_hits:
                continue

            seen_chunk_ids.add(chunk.chunk_id)
            seen_texts.add(norm_text)
            reason_str = "semantic similarity"
            if reasons:
                reason_str = f"semantic similarity + {', '.join(reasons)}"

            scored.append(
                RetrievedChunk(
                    chunk=chunk,
                    semantic_score=round(float(sem_score), 4),
                    lexical_bonus=round(bonus, 4),
                    score=round(combined, 4),
                    match_reason=reason_str,
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)

        if deduplicate_by_doc:
            deduped: List[RetrievedChunk] = []
            seen_docs: set[str] = set()
            for item in scored:
                if item.document_id not in seen_docs:
                    seen_docs.add(item.document_id)
                    deduped.append(item)
                if len(deduped) >= top_k:
                    break
            return deduped

        return scored[:top_k]

    def get_document_lookup(self) -> Dict[str, DocumentChunk]:
        """Map document_id -> first chunk for quick excerpt/citation verification."""
        lookup: Dict[str, DocumentChunk] = {}
        for chunk in self.vector_store.chunks:
            if chunk.document_id not in lookup:
                lookup[chunk.document_id] = chunk
        return lookup

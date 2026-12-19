"""Metadata-preserving text chunking for forensic documents."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

from src.ingestion.loader import ForensicDocument
from src.utils.config import DEFAULT_CHUNK_OVERLAP_WORDS, DEFAULT_CHUNK_SIZE_WORDS


@dataclass
class DocumentChunk:
    """A single indexed text chunk with full source provenance metadata."""

    chunk_id: str
    document_id: str
    case_id: str
    document_type: str
    title: str
    date: str
    relative_path: str
    chunk_index: int
    total_chunks: int
    page: int
    text: str
    embed_text: str
    related_records: List[str] = field(default_factory=list)
    is_uploaded: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "case_id": self.case_id,
            "document_type": self.document_type,
            "title": self.title,
            "date": self.date,
            "relative_path": self.relative_path,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            "page": self.page,
            "text": self.text,
            "embed_text": self.embed_text,
            "related_records": self.related_records,
            "is_uploaded": self.is_uploaded,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "DocumentChunk":
        return cls(
            chunk_id=str(data["chunk_id"]),
            document_id=str(data["document_id"]),
            case_id=str(data["case_id"]),
            document_type=str(data["document_type"]),
            title=str(data["title"]),
            date=str(data["date"]),
            relative_path=str(data["relative_path"]),
            chunk_index=int(data["chunk_index"]),
            total_chunks=int(data["total_chunks"]),
            page=int(data.get("page", 1)),
            text=str(data["text"]),
            embed_text=str(data.get("embed_text", data["text"])),
            related_records=list(data.get("related_records", [])),
            is_uploaded=bool(data.get("is_uploaded", False)),
        )


def _split_words_with_overlap(
    text: str,
    chunk_size: int,
    overlap: int,
) -> List[str]:
    """Split text into overlapping word windows while respecting sentence boundaries when possible."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return []

    words_total = sum(len(s.split()) for s in sentences)
    if words_total <= chunk_size:
        return ["\n".join(sentences)]

    chunks: List[str] = []
    current_sents: List[str] = []
    current_words = 0

    for sent in sentences:
        sent_words = sent.split()
        # Handle a single huge sentence gracefully
        if len(sent_words) > chunk_size:
            if current_sents:
                chunks.append(" ".join(current_sents))
                current_sents = []
                current_words = 0
            step = max(1, chunk_size - overlap)
            for i in range(0, len(sent_words), step):
                chunks.append(" ".join(sent_words[i : i + chunk_size]))
            continue

        if current_words + len(sent_words) > chunk_size and current_sents:
            chunks.append("\n".join(current_sents))
            # Build overlap tail from trailing sentences
            overlap_sents: List[str] = []
            overlap_count = 0
            for prev in reversed(current_sents):
                pw = len(prev.split())
                if overlap_count + pw <= overlap:
                    overlap_sents.insert(0, prev)
                    overlap_count += pw
                else:
                    break
            current_sents = overlap_sents
            current_words = overlap_count

        current_sents.append(sent)
        current_words += len(sent_words)

    if current_sents:
        chunks.append("\n".join(current_sents))

    return chunks


def chunk_document(
    doc: ForensicDocument,
    chunk_size_words: int = DEFAULT_CHUNK_SIZE_WORDS,
    overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
) -> List[DocumentChunk]:
    """Divide a ForensicDocument into overlapping chunks with full metadata preservation."""
    page_entries = doc.pages if doc.pages else [(1, doc.text)]
    raw_segments: List[tuple[int, str]] = []

    for page_num, page_text in page_entries:
        for piece in _split_words_with_overlap(page_text, chunk_size_words, overlap_words):
            raw_segments.append((page_num, piece))

    if not raw_segments and doc.text:
        raw_segments = [(1, doc.text)]

    total = len(raw_segments)
    chunks: List[DocumentChunk] = []
    for idx, (page_num, seg_text) in enumerate(raw_segments):
        header = (
            f"Document ID: {doc.document_id} | Type: {doc.document_type} | "
            f"Title: {doc.title} | Date: {doc.date}"
        )
        embed_text = seg_text if doc.document_id in seg_text else f"{header}\n{seg_text}"
        chunks.append(
            DocumentChunk(
                chunk_id=f"{doc.document_id}::chunk_{idx}",
                document_id=doc.document_id,
                case_id=doc.case_id,
                document_type=doc.document_type,
                title=doc.title,
                date=doc.date,
                relative_path=doc.relative_path,
                chunk_index=idx,
                total_chunks=total,
                page=page_num,
                text=seg_text,
                embed_text=embed_text,
                related_records=list(doc.related_records),
                is_uploaded=doc.is_uploaded,
            )
        )
    return chunks


def chunk_documents(
    docs: List[ForensicDocument],
    chunk_size_words: int = DEFAULT_CHUNK_SIZE_WORDS,
    overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS,
) -> List[DocumentChunk]:
    """Chunk a list of ForensicDocuments sequentially."""
    all_chunks: List[DocumentChunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size_words, overlap_words))
    return all_chunks

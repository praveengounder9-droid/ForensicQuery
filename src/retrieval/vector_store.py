"""Persistent FAISS vector store with metadata tracking and incremental updates."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np

from src.ingestion.chunker import DocumentChunk, chunk_documents
from src.ingestion.loader import ForensicDocument
from src.retrieval.embedder import EmbeddingModel
from src.utils.config import VECTOR_STORE_DIR


class ForensicVectorStore:
    """Manages a FAISS IndexFlatIP index paired with chunk metadata on disk."""

    INDEX_FILENAME = "faiss.index"
    CHUNKS_FILENAME = "chunks_metadata.json"
    MANIFEST_FILENAME = "index_manifest.json"

    def __init__(
        self,
        embedder: EmbeddingModel,
        store_dir: Path = VECTOR_STORE_DIR,
    ) -> None:
        self.embedder = embedder
        self.store_dir = Path(store_dir)
        self.index: Optional[faiss.Index] = None
        self.chunks: List[DocumentChunk] = []
        self.doc_hashes: Dict[str, str] = {}
        self.built_at: Optional[str] = None

    @property
    def index_path(self) -> Path:
        return self.store_dir / self.INDEX_FILENAME

    @property
    def chunks_path(self) -> Path:
        return self.store_dir / self.CHUNKS_FILENAME

    @property
    def manifest_path(self) -> Path:
        return self.store_dir / self.MANIFEST_FILENAME

    def exists_on_disk(self) -> bool:
        return self.index_path.is_file() and self.chunks_path.is_file()

    def build_from_documents(self, docs: List[ForensicDocument]) -> int:
        """Build a fresh FAISS index from ForensicDocuments and persist it."""
        chunks = chunk_documents(docs)
        texts = [c.embed_text for c in chunks]
        vectors = self.embedder.encode_texts(texts)

        dim = vectors.shape[1] if vectors.size else 384
        index = faiss.IndexFlatIP(dim)
        if vectors.shape[0] > 0:
            index.add(vectors)

        self.index = index
        self.chunks = chunks
        self.doc_hashes = {doc.document_id: doc.content_hash for doc in docs}
        self.built_at = datetime.now(timezone.utc).isoformat()
        self.save()
        return len(chunks)

    def add_documents(self, docs: List[ForensicDocument]) -> int:
        """Incrementally add only new/unindexed documents to the existing FAISS index."""
        if self.index is None:
            if self.exists_on_disk():
                self.load()
            else:
                return self.build_from_documents(docs)

        new_docs = [
            doc
            for doc in docs
            if doc.document_id not in self.doc_hashes
            and doc.content_hash not in self.doc_hashes.values()
        ]
        if not new_docs:
            return 0

        new_chunks = chunk_documents(new_docs)
        if not new_chunks:
            return 0

        vectors = self.embedder.encode_texts([c.embed_text for c in new_chunks])
        self.index.add(vectors)
        self.chunks.extend(new_chunks)
        for doc in new_docs:
            self.doc_hashes[doc.document_id] = doc.content_hash
        self.built_at = datetime.now(timezone.utc).isoformat()
        self.save()
        return len(new_chunks)

    def save(self) -> None:
        """Persist FAISS binary index, chunk metadata, and manifest JSON."""
        self.store_dir.mkdir(parents=True, exist_ok=True)
        if self.index is None:
            raise ValueError("Cannot save an uninitialized FAISS index.")
        faiss.write_index(self.index, str(self.index_path))
        self.chunks_path.write_text(
            json.dumps([c.to_dict() for c in self.chunks], indent=2),
            encoding="utf-8",
        )
        manifest = {
            "embedding_model": self.embedder.model_name,
            "num_chunks": len(self.chunks),
            "num_documents": len(self.doc_hashes),
            "doc_hashes": self.doc_hashes,
            "built_at": self.built_at,
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def load(self) -> None:
        """Reload FAISS index and chunk metadata from disk."""
        if not self.exists_on_disk():
            raise FileNotFoundError(f"Vector store files not found in {self.store_dir}")
        self.index = faiss.read_index(str(self.index_path))
        raw_chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
        self.chunks = [DocumentChunk.from_dict(item) for item in raw_chunks]
        if self.manifest_path.is_file():
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            self.doc_hashes = dict(manifest.get("doc_hashes", {}))
            self.built_at = manifest.get("built_at")
        else:
            self.doc_hashes = {c.document_id: c.document_id for c in self.chunks}

    def load_or_build(self, docs: List[ForensicDocument]) -> Tuple[str, int]:
        """Load existing index if present and sync new docs; otherwise build from scratch."""
        if self.exists_on_disk():
            self.load()
            added = self.add_documents(docs)
            if added > 0:
                return "updated", added
            return "loaded", len(self.chunks)
        built = self.build_from_documents(docs)
        return "built", built

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Run raw vector similarity search returning (DocumentChunk, cosine_score)."""
        if self.index is None or self.index.ntotal == 0:
            return []
        k = min(max(1, top_k), self.index.ntotal)
        scores, indices = self.index.search(query_vector, k)
        results: List[Tuple[DocumentChunk, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append((self.chunks[idx], float(score)))
        return results

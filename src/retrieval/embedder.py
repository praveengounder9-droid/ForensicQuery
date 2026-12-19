"""SentenceTransformer embedding wrapper with lazy initialization and offline-safe cache fallback."""

from __future__ import annotations

import threading
from typing import List, Optional

import numpy as np

from src.utils.config import DEFAULT_EMBEDDING_MODEL


class EmbeddingModel:
    """Loads all-MiniLM-L6-v2 once and generates L2-normalized dense embeddings."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        lazy: bool = False,
    ) -> None:
        self.model_name = model_name
        self._lock = threading.Lock()
        self._model: Optional[object] = None
        if not lazy:
            self._ensure_model()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                try:
                    self._model = SentenceTransformer(self.model_name, local_files_only=True)
                except Exception:
                    self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode document or chunk strings into float32 unit vectors."""
        model = self._ensure_model()
        if not texts:
            dim = model.get_sentence_embedding_dimension() or 384
            return np.zeros((0, dim), dtype=np.float32)
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single user query into a (1, dim) float32 unit vector."""
        return self.encode_texts([query], batch_size=1)

"""Dense embeddings with BAAI/bge-large-en-v1.5 (1024-dim, L2-normalized)."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING

from .config import BGE_QUERY_INSTRUCTION, EMBEDDING_DIM, Settings
from .devices import resolve_device

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class Embedder:
    """Lazy, thread-safe wrapper. ``embed_*`` calls are blocking; run them via ``asyncio.to_thread``."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model: SentenceTransformer | None = None
        self._lock = threading.Lock()

    def _load(self) -> SentenceTransformer:
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(self._settings.embedding_model, device=resolve_device(self._settings.device))
                model.max_seq_length = 512
                dim = model.get_sentence_embedding_dimension()
                if dim != EMBEDDING_DIM:
                    raise RuntimeError(
                        f"{self._settings.embedding_model} produces {dim}-dim vectors; schema expects {EMBEDDING_DIM}"
                    )
                self._model = model
            return self._model

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._load().encode(
            list(texts),
            batch_size=self._settings.embed_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[float(x) for x in row] for row in vectors]

    def embed_query(self, query: str) -> list[float]:
        vector = self._load().encode(
            BGE_QUERY_INSTRUCTION + query,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [float(x) for x in vector]

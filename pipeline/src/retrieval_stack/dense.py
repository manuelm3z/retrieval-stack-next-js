from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from .bm25 import ScoredChunk
from .chunks import Chunk
from .embeddings import (
    DEFAULT_BATCH_SIZE,
    MODEL_ID,
    MODEL_REVISION,
    PASSAGE_PREFIX,
    QUERY_PREFIX,
    Encoder,
    embed_texts,
    l2_normalize_rows,
    normalize_text,
)

DEFAULT_TOP_K = 10


def _prepare_chunks(chunks: Iterable[Chunk]) -> tuple[Chunk, ...]:
    chunk_tuple = tuple(chunks)
    seen_ids: set[str] = set()
    for chunk in chunk_tuple:
        if not isinstance(chunk, Chunk):
            raise TypeError(
                "chunks must contain Chunk records, "
                f"got {type(chunk).__name__}"
            )
        if chunk.chunk_id in seen_ids:
            raise ValueError(f"duplicate chunk_id: {chunk.chunk_id!r}")
        seen_ids.add(chunk.chunk_id)
    return chunk_tuple


def _validate_top_k(top_k: object) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError(f"top_k must be an integer, got {type(top_k).__name__}")
    if top_k < 0:
        raise ValueError(f"top_k must be non-negative, got {top_k}")
    return top_k


def cosine_scores(query_vector: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    query = np.asarray(query_vector, dtype=np.float64)
    matrix = np.asarray(vectors, dtype=np.float64)
    if query.ndim != 1:
        raise ValueError(
            f"query_vector must be 1D, got shape {query.shape}"
        )
    if matrix.ndim != 2:
        raise ValueError(f"vectors must be 2D, got shape {matrix.shape}")
    if query.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"query dimension {query.shape[0]} does not match "
            f"vector dimension {matrix.shape[1]}"
        )
    if not np.all(np.isfinite(query)):
        raise ValueError("query_vector must contain only finite values")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("vectors must contain only finite values")

    query_norm = float(np.linalg.norm(query))
    if query_norm == 0.0:
        return np.zeros(matrix.shape[0], dtype=np.float64)

    matrix_norms = np.linalg.norm(matrix, axis=1)
    denominators = matrix_norms * query_norm
    scores = np.zeros(matrix.shape[0], dtype=np.float64)
    nonzero = denominators > 0
    if np.any(nonzero):
        scores[nonzero] = (matrix[nonzero] @ query) / denominators[nonzero]
    return np.clip(scores, -1.0, 1.0)


class DenseIndex:
    """Normalized-vector cosine search over chunk records."""

    def __init__(
        self,
        chunks: Iterable[Chunk],
        vectors: np.ndarray,
        *,
        model_id: str = MODEL_ID,
        revision: str = MODEL_REVISION,
    ) -> None:
        chunk_tuple = _prepare_chunks(chunks)
        raw_vectors = np.asarray(vectors, dtype=np.float64)
        if raw_vectors.ndim != 2:
            raise ValueError(
                f"vectors must be 2D, got shape {raw_vectors.shape}"
            )
        if raw_vectors.shape[0] != len(chunk_tuple):
            raise ValueError(
                f"expected {len(chunk_tuple)} vectors, got {raw_vectors.shape[0]}"
            )
        if raw_vectors.shape[1] <= 0:
            raise ValueError("vectors must have positive dimension")
        if not np.all(np.isfinite(raw_vectors)):
            raise ValueError("vectors must contain only finite values")

        self.chunks: tuple[Chunk, ...] = chunk_tuple
        self.vectors: np.ndarray = l2_normalize_rows(raw_vectors)
        self.model_id: str = model_id
        self.revision: str = revision
        self.dimensions: int = int(self.vectors.shape[1])
        self._non_zero_rows: np.ndarray = (
            np.linalg.norm(self.vectors.astype(np.float64), axis=1) > 0
        )

    @classmethod
    def build(
        cls,
        chunks: Iterable[Chunk],
        *,
        cache_dir: str | Path,
        model_id: str = MODEL_ID,
        revision: str = MODEL_REVISION,
        prefix: str = PASSAGE_PREFIX,
        batch_size: int = DEFAULT_BATCH_SIZE,
        encoder: Encoder | None = None,
    ) -> "DenseIndex":
        chunk_tuple = _prepare_chunks(chunks)
        vectors = embed_texts(
            [chunk.text for chunk in chunk_tuple],
            model_id,
            revision,
            cache_dir,
            prefix=prefix,
            batch_size=batch_size,
            encoder=encoder,
        )
        return cls(
            chunk_tuple,
            vectors,
            model_id=model_id,
            revision=revision,
        )

    def search(
        self, query_vector: np.ndarray, top_k: int = DEFAULT_TOP_K
    ) -> list[ScoredChunk]:
        top_k = _validate_top_k(top_k)
        query = np.asarray(query_vector, dtype=np.float64)
        if query.ndim != 1:
            raise ValueError(f"query_vector must be 1D, got shape {query.shape}")
        if query.shape[0] != self.dimensions:
            raise ValueError(
                f"query dimension {query.shape[0]} does not match "
                f"index dimension {self.dimensions}"
            )
        if not np.all(np.isfinite(query)):
            raise ValueError("query_vector must contain only finite values")
        if top_k == 0 or self.dimensions == 0 or np.linalg.norm(query) == 0.0:
            return []

        scores = cosine_scores(query, self.vectors)
        ranked = sorted(
            (
                (self.chunks[index], float(scores[index]))
                for index in range(len(self.chunks))
                if self._non_zero_rows[index]
            ),
            key=lambda item: (-item[1], item[0].chunk_id),
        )
        return [
            ScoredChunk(chunk=chunk, score=score)
            for chunk, score in ranked[:top_k]
        ]

    def search_text(
        self,
        query: str,
        *,
        cache_dir: str | Path,
        encoder: Encoder | None = None,
        top_k: int = DEFAULT_TOP_K,
        prefix: str = QUERY_PREFIX,
    ) -> list[ScoredChunk]:
        if not isinstance(query, str):
            raise TypeError(f"query must be a string, got {type(query).__name__}")
        if not normalize_text(query):
            return []
        query_vector = embed_texts(
            [query],
            self.model_id,
            self.revision,
            cache_dir,
            prefix=prefix,
            encoder=encoder,
        )[0]
        return self.search(query_vector, top_k=top_k)


def cosine_search(
    chunks: Sequence[Chunk],
    vectors: np.ndarray,
    query_vector: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
) -> list[ScoredChunk]:
    return DenseIndex(chunks, vectors).search(query_vector, top_k=top_k)

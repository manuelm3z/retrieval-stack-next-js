from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Protocol

import numpy as np

from .bm25 import ScoredChunk

RERANKER_MODEL_ID = "Horizon-Labs/multilingual-reranker-small"
RERANKER_MODEL_REVISION = "71cee4be46041e0d204350b57189e5903fe735e1"
RERANKER_MODEL_LICENSE = "apache-2.0"
RERANKER_BROWSER_DTYPE = "q8"
RERANKER_BROWSER_FILE = "onnx/model_quantized.onnx"

DEFAULT_TOP_N = 20
MIN_CANDIDATES = 20
MAX_CANDIDATES = 50
MAX_SEQUENCE_LENGTH = 512
DEFAULT_DEVICE = "cpu"


class RerankError(ValueError):
    """Raised when reranker inputs or model scores are invalid."""


class PairScorer(Protocol):
    def predict(
        self,
        sentences: Sequence[tuple[str, str]],
        **kwargs: Any,
    ) -> Any: ...


def _validate_top_n(top_n: object) -> int:
    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise TypeError(f"top_n must be an integer, got {type(top_n).__name__}")
    if top_n < 0:
        raise ValueError(f"top_n must be non-negative, got {top_n}")
    return top_n


def _prepare_candidates(candidates: Iterable[ScoredChunk]) -> tuple[ScoredChunk, ...]:
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Iterable):
        raise TypeError(
            "candidates must be an iterable of ScoredChunk records, "
            f"got {type(candidates).__name__}"
        )
    candidate_tuple = tuple(candidates)
    for candidate in candidate_tuple:
        if not isinstance(candidate, ScoredChunk):
            raise TypeError(
                "candidates must contain ScoredChunk records, "
                f"got {type(candidate).__name__}"
            )
    if len(candidate_tuple) > MAX_CANDIDATES:
        raise RerankError(
            f"candidates must contain at most {MAX_CANDIDATES} records, "
            f"got {len(candidate_tuple)}"
        )
    return candidate_tuple


def _prepare_model(model: object) -> PairScorer:
    predict = getattr(model, "predict", None)
    if not callable(predict):
        raise TypeError("model must expose a callable predict(pairs) method")
    return model  # type: ignore[return-value]


def _validate_scores(raw: object, expected_count: int) -> np.ndarray:
    try:
        scores = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise RerankError(f"model returned non-numeric scores: {exc}") from exc
    if scores.ndim == 2 and scores.shape[1] == 1:
        scores = scores[:, 0]
    if scores.ndim != 1:
        raise RerankError(
            f"model must return one score per candidate, got shape {scores.shape}"
        )
    if scores.shape[0] != expected_count:
        raise RerankError(
            f"model returned {scores.shape[0]} scores for {expected_count} candidates"
        )
    if not np.all(np.isfinite(scores)):
        raise RerankError("model returned non-finite scores")
    return scores


def rerank(
    query: str,
    candidates: Iterable[ScoredChunk],
    model: PairScorer,
    top_n: int = DEFAULT_TOP_N,
) -> list[ScoredChunk]:
    """Rescore a candidate window with a cross-encoder and keep the top N.

    Only the supplied candidates are ranked; no new chunks are introduced.
    Scores are the raw cross-encoder scores, sorted descending. Equal scores
    break ties deterministically by ``chunk_id`` ascending.
    """
    if not isinstance(query, str):
        raise TypeError(f"query must be a string, got {type(query).__name__}")
    limit = _validate_top_n(top_n)
    candidate_tuple = _prepare_candidates(candidates)
    scorer = _prepare_model(model)

    if limit == 0 or not candidate_tuple or not query.strip():
        return []

    pairs = [(query, candidate.chunk.text) for candidate in candidate_tuple]
    raw_scores = scorer.predict(
        pairs,
        batch_size=len(pairs),
        show_progress_bar=False,
    )
    scores = _validate_scores(raw_scores, len(candidate_tuple))

    ranked = sorted(
        (
            (candidate, float(score))
            for candidate, score in zip(candidate_tuple, scores, strict=True)
        ),
        key=lambda item: (-item[1], item[0].chunk_id),
    )
    return [
        ScoredChunk(chunk=candidate.chunk, score=score)
        for candidate, score in ranked[:limit]
    ]


def load_reranker(
    model_id: str = RERANKER_MODEL_ID,
    revision: str = RERANKER_MODEL_REVISION,
    *,
    device: str = DEFAULT_DEVICE,
    max_length: int = MAX_SEQUENCE_LENGTH,
) -> PairScorer:
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("revision must be a non-empty string")
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
        raise ValueError(f"max_length must be a positive integer, got {max_length!r}")

    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        model_id,
        revision=revision,
        device=device,
        max_length=max_length,
    )

from __future__ import annotations

import numpy as np
import pytest

from retrieval_stack.bm25 import ScoredChunk
from retrieval_stack.chunks import Chunk
from retrieval_stack.rerank import (
    MAX_CANDIDATES,
    RERANKER_MODEL_ID,
    RERANKER_MODEL_REVISION,
    RerankError,
    load_reranker,
    rerank,
)
from retrieval_stack.tokenize import TOKENIZER_ID


def _chunk(chunk_id: str, text: str | None = None) -> Chunk:
    value = text or f"text for {chunk_id}"
    return Chunk(
        chunk_id=chunk_id,
        page_path=f"docs/{chunk_id}.mdx",
        heading_path=(),
        text=value,
        start_offset=0,
        end_offset=len(value),
        chunker="fixed",
        config={"tokenizer": TOKENIZER_ID},
    )


def _scored(chunk_id: str, score: float = 1.0) -> ScoredChunk:
    return ScoredChunk(chunk=_chunk(chunk_id), score=score)


class FakeModel:
    def __init__(self, scores: dict[str, float] | None = None) -> None:
        self.calls: list[dict[str, object]] = []
        self._scores = scores

    def predict(self, pairs, **kwargs):
        pairs = list(pairs)
        self.calls.append({"pairs": pairs, "kwargs": kwargs})
        if self._scores is None:
            return np.arange(len(pairs), dtype=np.float32)
        return np.asarray(
            [self._scores[passage] for _, passage in pairs], dtype=np.float32
        )


def test_rerank_changes_order_and_preserves_candidate_identity() -> None:
    a, b, c = _chunk("a", "passage a"), _chunk("b", "passage b"), _chunk("c", "passage c")
    candidates = [
        ScoredChunk(chunk=a, score=0.03),
        ScoredChunk(chunk=b, score=0.02),
        ScoredChunk(chunk=c, score=0.01),
    ]
    model = FakeModel({"passage a": 0.1, "passage b": 0.9, "passage c": 0.5})

    results = rerank("query", candidates, model, top_n=3)

    assert [result.chunk_id for result in results] == ["b", "c", "a"]
    assert [result.score for result in results] == pytest.approx([0.9, 0.5, 0.1])
    assert [result.chunk for result in results] == [b, c, a]
    assert results[0].chunk is b
    assert results[1].chunk is c
    assert results[2].chunk is a
    assert model.calls[0]["pairs"] == [
        ("query", "passage a"),
        ("query", "passage b"),
        ("query", "passage c"),
    ]


def test_rerank_breaks_ties_stably_by_chunk_id() -> None:
    model = FakeModel({"text for z": 1.0, "text for a": 1.0, "text for m": 0.5})

    first = rerank("query", [_scored("z"), _scored("a"), _scored("m")], model, top_n=3)
    second = rerank("query", [_scored("a"), _scored("z"), _scored("m")], model, top_n=3)

    assert [result.chunk_id for result in first] == ["a", "z", "m"]
    assert [result.chunk_id for result in second] == ["a", "z", "m"]
    assert first[0].score == pytest.approx(first[1].score)


def test_rerank_handles_empty_inputs_blank_query_and_top_n_zero() -> None:
    model = FakeModel()

    assert rerank("query", [], model, top_n=5) == []
    assert rerank("   ", [_scored("a")], model, top_n=5) == []
    assert rerank("query", [_scored("a")], model, top_n=0) == []
    assert model.calls == []


def test_rerank_returns_all_candidates_when_fewer_than_top_n() -> None:
    model = FakeModel({"text for a": 0.2, "text for b": 0.8})

    results = rerank("query", [_scored("a"), _scored("b")], model, top_n=5)

    assert [result.chunk_id for result in results] == ["b", "a"]
    assert len(results) == 2


def test_rerank_truncates_to_top_n_and_keeps_only_candidates() -> None:
    candidates = [_scored(f"c{index}") for index in range(6)]
    model = FakeModel({f"text for c{index}": float(index) for index in range(6)})

    results = rerank("query", candidates, model, top_n=2)

    assert [result.chunk_id for result in results] == ["c5", "c4"]
    assert {result.chunk_id for result in results} <= {c.chunk_id for c in candidates}
    assert results[0].chunk is candidates[5].chunk


def test_rerank_accepts_two_dimensional_single_column_scores() -> None:
    class ColumnModel:
        def predict(self, pairs, **kwargs):
            return np.asarray([[0.3], [0.7]], dtype=np.float32)

    results = rerank("query", [_scored("a"), _scored("b")], ColumnModel(), top_n=2)

    assert [result.chunk_id for result in results] == ["b", "a"]
    assert [result.score for result in results] == pytest.approx([0.7, 0.3])


def test_rerank_validates_parameters_candidates_and_model() -> None:
    model = FakeModel()

    with pytest.raises(TypeError, match="query"):
        rerank(123, [_scored("a")], model)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_n"):
        rerank("query", [_scored("a")], model, top_n=-1)
    with pytest.raises(TypeError, match="top_n"):
        rerank("query", [_scored("a")], model, top_n=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="top_n"):
        rerank("query", [_scored("a")], model, top_n=1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ScoredChunk"):
        rerank("query", [_chunk("a")], model)  # type: ignore[list-item]
    with pytest.raises(TypeError, match="candidates"):
        rerank("query", "abc", model)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="predict"):
        rerank("query", [_scored("a")], object())

    too_many = [_scored(f"c{index}") for index in range(MAX_CANDIDATES + 1)]
    with pytest.raises(RerankError, match="at most"):
        rerank("query", too_many, model, top_n=5)


def test_rerank_rejects_invalid_model_scores() -> None:
    class ShortModel:
        def predict(self, pairs, **kwargs):
            return np.asarray([0.1], dtype=np.float32)

    class NaNModel:
        def predict(self, pairs, **kwargs):
            return np.asarray([0.1, float("nan")], dtype=np.float32)

    class StringModel:
        def predict(self, pairs, **kwargs):
            return ["a", "b"]

    candidates = [_scored("a"), _scored("b")]
    with pytest.raises(RerankError, match="scores"):
        rerank("query", candidates, ShortModel(), top_n=2)
    with pytest.raises(RerankError, match="finite"):
        rerank("query", candidates, NaNModel(), top_n=2)
    with pytest.raises(RerankError, match="non-numeric"):
        rerank("query", candidates, StringModel(), top_n=2)


def test_load_reranker_pins_model_revision_and_limits(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeCrossEncoder:
        def __init__(self, model_id, **kwargs):
            captured["model_id"] = model_id
            captured["kwargs"] = kwargs

    import sentence_transformers

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", FakeCrossEncoder)

    model = load_reranker()

    assert isinstance(model, FakeCrossEncoder)
    assert captured["model_id"] == RERANKER_MODEL_ID
    assert captured["kwargs"] == {
        "revision": RERANKER_MODEL_REVISION,
        "device": "cpu",
        "max_length": 512,
    }

    with pytest.raises(ValueError, match="max_length"):
        load_reranker(max_length=0)
    with pytest.raises(ValueError, match="revision"):
        load_reranker(revision="")

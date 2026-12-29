from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from retrieval_stack.chunks import Chunk
from retrieval_stack.dense import DenseIndex, cosine_scores, cosine_search
from retrieval_stack.embeddings import (
    MODEL_ID,
    MODEL_REVISION,
    PASSAGE_PREFIX,
    QUERY_PREFIX,
)
from retrieval_stack.tokenize import TOKENIZER_ID


def _chunk(
    chunk_id: str,
    text: str = "texto",
    *,
    page_path: str | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        page_path=page_path or f"docs/{chunk_id}.mdx",
        heading_path=(),
        text=text,
        start_offset=0,
        end_offset=len(text),
        chunker="fixed",
        config={"tokenizer": TOKENIZER_ID},
    )


def _fake_raw_vectors(sentences: list[str]) -> np.ndarray:
    rows = []
    for text in sentences:
        rows.append(
            [
                1.0 + len(text) % 3,
                float(sum(ord(char) for char in text) % 11) + 0.5,
                float(len(text) % 5) + 1.0,
            ]
        )
    return np.asarray(rows, dtype=np.float32)


class FakeEncoder:
    def __init__(self, fn=None) -> None:
        self.calls: list[dict[str, object]] = []
        self._fn = fn or _fake_raw_vectors

    def encode(self, sentences, **kwargs) -> np.ndarray:
        texts = list(sentences)
        self.calls.append({"sentences": texts, **kwargs})
        return self._fn(texts)


def test_cosine_scores_orders_by_similarity_without_nan() -> None:
    chunks = [
        _chunk("a"),
        _chunk("b"),
        _chunk("c"),
        _chunk("d"),
    ]
    vectors = np.asarray(
        [
            [1.0, 0.0],
            [0.8, 0.6],
            [0.0, 1.0],
            [-1.0, 0.0],
        ],
        dtype=np.float32,
    )
    index = DenseIndex(chunks, vectors)

    results = index.search(np.asarray([1.0, 0.0]), top_k=10)

    assert [result.chunk_id for result in results] == ["a", "b", "c", "d"]
    assert [round(result.score, 6) for result in results] == [1.0, 0.8, 0.0, -1.0]
    assert all(np.isfinite(result.score) for result in results)


def test_cosine_scores_normalizes_unnormalized_inputs_and_zero_rows() -> None:
    scores = cosine_scores(
        np.asarray([2.0, 0.0]),
        np.asarray([[3.0, 0.0], [0.0, 4.0], [0.0, 0.0]]),
    )

    assert scores == pytest.approx([1.0, 0.0, 0.0])
    assert np.all(np.isfinite(scores))
    assert np.array_equal(
        cosine_scores(np.asarray([0.0, 0.0]), np.asarray([[3.0, 0.0]])),
        np.asarray([0.0]),
    )

    with pytest.raises(ValueError, match="dimension"):
        cosine_scores(np.asarray([1.0, 2.0]), np.asarray([[1.0, 2.0, 3.0]]))


def test_search_ties_break_by_chunk_id_and_ignore_input_order() -> None:
    chunks = [_chunk("z"), _chunk("a"), _chunk("m")]
    vectors = np.asarray(
        [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32
    )
    index = DenseIndex(chunks, vectors)

    results = index.search(np.asarray([1.0, 0.0]), top_k=10)

    assert [result.chunk_id for result in results] == ["a", "m", "z"]
    assert results == index.search(np.asarray([1.0, 0.0]), top_k=10)
    assert [result.chunk_id for result in results[:2]] == ["a", "m"]

    reversed_index = DenseIndex(list(reversed(chunks)), vectors)
    assert [
        (result.chunk_id, result.score) for result in reversed_index.search(
            np.asarray([1.0, 0.0]), top_k=10
        )
    ] == [(result.chunk_id, result.score) for result in results]


def test_zero_query_and_zero_document_vectors_are_handled() -> None:
    chunks = [_chunk("zero"), _chunk("a"), _chunk("b")]
    vectors = np.asarray(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32
    )
    index = DenseIndex(chunks, vectors)

    assert index.search(np.asarray([0.0, 0.0]), top_k=10) == []

    results = index.search(np.asarray([1.0, 0.0]), top_k=10)
    assert [result.chunk_id for result in results] == ["a", "b"]
    assert all(np.isfinite(result.score) for result in results)
    assert cosine_search(chunks, vectors, np.asarray([1.0, 0.0])) == results


def test_search_validates_top_k_dimensions_and_duplicate_ids() -> None:
    index = DenseIndex([_chunk("a")], np.asarray([[1.0, 0.0]]))

    assert index.search(np.asarray([1.0, 0.0]), top_k=0) == []
    with pytest.raises(ValueError, match="top_k"):
        index.search(np.asarray([1.0, 0.0]), top_k=-1)
    with pytest.raises(TypeError, match="top_k"):
        index.search(np.asarray([1.0, 0.0]), top_k=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="query dimension"):
        index.search(np.asarray([1.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="query_vector must be 1D"):
        index.search(np.asarray([[1.0, 0.0]]))
    with pytest.raises(ValueError, match="finite"):
        index.search(np.asarray([float("nan"), 0.0]))
    with pytest.raises(ValueError, match="duplicate chunk_id"):
        DenseIndex([_chunk("a"), _chunk("a")], np.ones((2, 2)))
    with pytest.raises(ValueError, match="expected 1 vectors"):
        DenseIndex([_chunk("a")], np.ones((2, 2)))
    with pytest.raises(TypeError, match="Chunk records"):
        DenseIndex(["nope"], np.ones((1, 2)))  # type: ignore[list-item]


def test_build_and_search_text_use_e5_prefixes_and_cache(tmp_path: Path) -> None:
    encoder = FakeEncoder()
    chunks = [_chunk("a", "Cáché de datos"), _chunk("b", "Instalación")]

    index = DenseIndex.build(
        chunks,
        cache_dir=tmp_path,
        encoder=encoder,
    )
    results = index.search_text(
        "¿Cómo funciona la caché?",
        cache_dir=tmp_path,
        encoder=encoder,
        top_k=2,
    )
    cached_results = index.search_text(
        "¿Cómo funciona la caché?",
        cache_dir=tmp_path,
        encoder=encoder,
        top_k=2,
    )

    assert index.model_id == MODEL_ID
    assert index.revision == MODEL_REVISION
    assert index.dimensions == 3
    assert encoder.calls[0]["sentences"] == [
        f"{PASSAGE_PREFIX}Cáché de datos",
        f"{PASSAGE_PREFIX}Instalación",
    ]
    assert encoder.calls[1]["sentences"] == [
        f"{QUERY_PREFIX}¿Cómo funciona la caché?"
    ]
    assert len(encoder.calls) == 2
    assert results == cached_results
    assert len(results) == 2

    assert index.search_text("   ", cache_dir=tmp_path, encoder=encoder) == []
    assert len(encoder.calls) == 2


def test_semantic_smoke_fixture_ranks_english_caching_for_spanish_query() -> None:
    fixture_path = Path(__file__).parent / "fixtures" / "e5_smoke_vectors.json"
    import json

    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    passages = fixture["passages"]
    queries = fixture["queries"]
    chunks = [
        Chunk(
            chunk_id=f"smoke::{item['id']}",
            page_path=item["page_path"],
            heading_path=tuple(item.get("heading_path", [])),
            text=item["text"],
            start_offset=0,
            end_offset=len(item["text"]),
            chunker="fixed",
            config={"tokenizer": TOKENIZER_ID},
        )
        for item in passages
    ]
    vectors = np.asarray([item["vector"] for item in passages], dtype=np.float32)
    index = DenseIndex(
        chunks,
        vectors,
        model_id=fixture["model_id"],
        revision=fixture["revision"],
    )

    for query in queries:
        results = index.search(
            np.asarray(query["vector"], dtype=np.float32), top_k=3
        )
        assert results
        assert results[0].page_path == query["expected_top_page"], query["id"]
        assert all(np.isfinite(result.score) for result in results)

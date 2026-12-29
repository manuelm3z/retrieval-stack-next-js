from __future__ import annotations

import json
from pathlib import Path

import pytest

from retrieval_stack.bm25 import ScoredChunk
from retrieval_stack.chunks import Chunk
from retrieval_stack.embeddings import MODEL_ID, MODEL_REVISION
from retrieval_stack.fusion import (
    DEFAULT_RRF_K,
    build_hybrid_report,
    rrf,
    rrf_trace,
)
from retrieval_stack.tokenize import TOKENIZER_ID


def _chunk(
    chunk_id: str,
    text: str = "text",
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


def _scored(chunk_id: str, score: float = 1.0) -> ScoredChunk:
    return ScoredChunk(chunk=_chunk(chunk_id), score=score)


def test_rrf_agreement_sums_reciprocal_ranks_and_ignores_source_scores() -> None:
    ranking = [_scored("a", 10.0), _scored("b", 5.0), _scored("c", 1.0)]

    results = rrf([ranking, ranking], k=60, top_k=10)

    assert [result.chunk_id for result in results] == ["a", "b", "c"]
    assert [result.score for result in results] == pytest.approx(
        [2 / 61, 2 / 62, 2 / 63]
    )


def test_rrf_disagreement_combines_ranks_from_both_lists() -> None:
    bm25 = [_scored("a"), _scored("b"), _scored("c")]
    dense = [_scored("c"), _scored("b"), _scored("d")]

    results = rrf([bm25, dense], k=60, top_k=10)

    assert [result.chunk_id for result in results] == ["c", "b", "a", "d"]
    assert [result.score for result in results] == pytest.approx(
        [
            1 / 63 + 1 / 61,
            1 / 62 + 1 / 62,
            1 / 61,
            1 / 63,
        ]
    )


def test_rrf_document_present_in_one_list_only_still_scores() -> None:
    results = rrf([[_scored("a")], [_scored("b"), _scored("c")]], k=60, top_k=10)

    assert {result.chunk_id for result in results} == {"a", "b", "c"}
    scores = {result.chunk_id: result.score for result in results}
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 61)
    assert scores["c"] == pytest.approx(1 / 62)


def test_rrf_deduplicates_repeated_chunk_ids_per_source() -> None:
    first_a = _scored("a")
    duplicate_a = _scored("a")

    results = rrf(
        [[first_a, duplicate_a, _scored("b")], [_scored("a")]],
        k=60,
        top_k=10,
    )

    assert [result.chunk_id for result in results] == ["a", "b"]
    assert results[0].score == pytest.approx(1 / 61 + 1 / 61)
    assert results[1].score == pytest.approx(1 / 62)
    assert results[0].chunk is first_a.chunk


def test_rrf_breaks_ties_stably_by_chunk_id() -> None:
    results = rrf(
        [[_scored("z"), _scored("a")], [_scored("a"), _scored("z")]],
        k=60,
        top_k=10,
    )

    assert [result.chunk_id for result in results] == ["a", "z"]
    assert results[0].score == pytest.approx(results[1].score)

    separate_sources = rrf(
        [[_scored("z")], [_scored("a")]],
        k=60,
        top_k=10,
    )
    assert [result.chunk_id for result in separate_sources] == ["a", "z"]


def test_rrf_handles_empty_inputs_and_top_k_zero() -> None:
    assert rrf([]) == []
    assert rrf([[], []]) == []
    assert rrf([[_scored("a")]], top_k=0) == []
    assert rrf([[_scored("a"), _scored("b")]], top_k=1)[0].chunk_id == "a"
    assert DEFAULT_RRF_K == 60


def test_rrf_validates_parameters_and_source_entries() -> None:
    with pytest.raises(ValueError, match="top_k"):
        rrf([[_scored("a")]], top_k=-1)
    with pytest.raises(TypeError, match="top_k"):
        rrf([[_scored("a")]], top_k=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="top_k"):
        rrf([[_scored("a")]], top_k=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="k"):
        rrf([[_scored("a")]], k=-1)
    with pytest.raises(ValueError, match="k"):
        rrf([[_scored("a")]], k=float("inf"))
    with pytest.raises(TypeError, match="k"):
        rrf([[_scored("a")]], k=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ScoredChunk"):
        rrf([[_chunk("a")]])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="rankings"):
        rrf("abc")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ranking"):
        rrf([_scored("a")])  # type: ignore[list-item]


def test_rrf_trace_reports_each_source_rank_and_fused_score() -> None:
    bm25 = [_scored("a"), _scored("b")]
    dense = [_scored("b"), _scored("c")]

    trace = rrf_trace(
        [bm25, dense],
        source_names=("bm25", "dense"),
        k=60,
        top_k=10,
    )

    assert [entry["chunk_id"] for entry in trace] == ["b", "a", "c"]
    assert [entry["rank"] for entry in trace] == [1, 2, 3]
    assert trace[0]["source_ranks"] == {"bm25": 2, "dense": 1}
    assert trace[0]["fused_score"] == pytest.approx(1 / 62 + 1 / 61)
    assert trace[1]["source_ranks"] == {"bm25": 1, "dense": None}
    assert trace[2]["source_ranks"] == {"bm25": None, "dense": 2}
    assert trace[0]["page_path"] == "docs/b.mdx"

    with pytest.raises(ValueError, match="source_names"):
        rrf_trace([bm25, dense], source_names=("bm25",))


def test_build_hybrid_report_records_trace_with_fake_encoder(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    (corpus / "docs").mkdir(parents=True)
    (corpus / "docs" / "caching.mdx").write_text(
        "# Caching\n\nNext.js caches data with the cache API.\n",
        encoding="utf-8",
    )
    (corpus / "docs" / "routing.mdx").write_text(
        "# Routing\n\nNext.js routes requests with the app router.\n",
        encoding="utf-8",
    )
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            [
                {
                    "id": "q1",
                    "query": "caching data",
                    "language": "en",
                    "relevant_pages": ["docs/caching.mdx"],
                }
            ]
        ),
        encoding="utf-8",
    )

    class FakeEncoder:
        def encode(self, sentences, **kwargs):
            rows = []
            for sentence in sentences:
                if sentence.startswith("query: "):
                    rows.append([1.0, 0.0])
                elif "caches" in sentence:
                    rows.append([1.0, 0.5])
                else:
                    rows.append([0.0, 1.0])
            import numpy as np

            return np.asarray(rows, dtype=np.float32)

    encoder = FakeEncoder()
    report = build_hybrid_report(
        corpus,
        questions_path,
        cache_dir=tmp_path / "cache",
        chunker="fixed",
        chunk_size_tokens=20,
        overlap_tokens=0,
        source_top_k=5,
        top_k=5,
        encoder=encoder,
    )

    assert report["rrf"]["k"] == DEFAULT_RRF_K
    assert report["rrf"]["source_top_k"] == 5
    assert report["rrf"]["top_k"] == 5
    assert report["dense"]["model_id"] == MODEL_ID
    assert report["dense"]["revision"] == MODEL_REVISION
    assert len(report["results"]) == 1
    result = report["results"][0]
    assert result["id"] == "q1"
    trace = result["trace"]
    assert trace
    assert trace[0]["chunk_id"] == "docs/caching.mdx::fixed::0000"
    assert trace[0]["rank"] == 1
    assert trace[0]["source_ranks"] == {"bm25": 1, "dense": 1}
    assert trace[0]["relevant_page"] is True
    expected_score = sum(
        1 / (DEFAULT_RRF_K + rank)
        for rank in trace[0]["source_ranks"].values()
        if rank is not None
    )
    assert trace[0]["fused_score"] == pytest.approx(round(expected_score, 6))
    assert all(
        entry["fused_score"] >= following["fused_score"]
        for entry, following in zip(trace, trace[1:])
    )

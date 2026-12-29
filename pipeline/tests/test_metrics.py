from __future__ import annotations

import pytest

from retrieval_stack.bm25 import ScoredChunk
from retrieval_stack.chunks import Chunk
from retrieval_stack.metrics import (
    aggregate_metrics,
    collapse_pages,
    latency_summary,
    recall_at_k,
    reciprocal_rank,
    score_ranking,
)
from retrieval_stack.tokenize import TOKENIZER_ID


def _scored(chunk_id: str, page_path: str) -> ScoredChunk:
    return ScoredChunk(
        chunk=Chunk(
            chunk_id=chunk_id,
            page_path=page_path,
            heading_path=(),
            text="text",
            start_offset=0,
            end_offset=4,
            chunker="fixed",
            config={"tokenizer": TOKENIZER_ID},
        ),
        score=1.0,
    )


def test_collapse_pages_keeps_first_occurrence_of_each_page() -> None:
    chunks = [
        _scored("a::0001", "a.mdx"),
        _scored("b::0000", "b.mdx"),
        _scored("a::0002", "a.mdx"),
        _scored("c::0000", "c.mdx"),
    ]

    assert collapse_pages(chunks) == ["a.mdx", "b.mdx", "c.mdx"]


def test_collapse_pages_rejects_invalid_input() -> None:
    with pytest.raises(TypeError):
        collapse_pages("a.mdx")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        collapse_pages(["a.mdx"])  # type: ignore[list-item]


def test_recall_at_k_perfect_cutoff_and_partial() -> None:
    relevant = ["a.mdx", "b.mdx"]

    assert recall_at_k(["a.mdx", "b.mdx", "c.mdx"], relevant, k=2) == 1.0
    assert recall_at_k(["a.mdx", "b.mdx", "c.mdx"], relevant, k=1) == 0.5
    assert recall_at_k(["a.mdx", "c.mdx"], relevant, k=2) == 0.5
    assert recall_at_k(["x.mdx", "y.mdx"], relevant, k=2) == 0.0


def test_recall_at_k_counts_relevant_page_once_and_ignores_duplicates() -> None:
    assert recall_at_k(["a.mdx"], ["a.mdx", "a.mdx"], k=1) == 1.0
    assert recall_at_k(["a.mdx", "a.mdx", "b.mdx"], ["b.mdx"], k=1) == 0.0
    assert recall_at_k(["a.mdx", "a.mdx", "b.mdx"], ["b.mdx"], k=2) == 1.0


def test_recall_at_k_cutoff_zero_and_empty_results() -> None:
    assert recall_at_k([], ["a.mdx"], k=5) == 0.0
    assert recall_at_k(["a.mdx"], ["a.mdx"], k=0) == 0.0


def test_recall_at_k_cutoff_beyond_ranking_includes_all_pages() -> None:
    assert recall_at_k(["a.mdx"], ["a.mdx", "b.mdx"], k=10) == 0.5


def test_recall_at_k_validation() -> None:
    with pytest.raises(ValueError):
        recall_at_k(["a.mdx"], [], k=1)
    with pytest.raises(ValueError):
        recall_at_k(["a.mdx"], ["a.mdx"], k=-1)
    with pytest.raises(TypeError):
        recall_at_k(["a.mdx"], ["a.mdx"], k=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        recall_at_k(["a.mdx"], ["a.mdx"], k=1.5)  # type: ignore[arg-type]


def test_reciprocal_rank_positions_and_misses() -> None:
    assert reciprocal_rank(["a.mdx"], ["a.mdx"]) == 1.0
    assert reciprocal_rank(["x.mdx", "a.mdx"], ["a.mdx"]) == 0.5
    assert reciprocal_rank(["x.mdx", "y.mdx", "a.mdx"], ["a.mdx"]) == pytest.approx(
        1 / 3
    )
    assert reciprocal_rank(["x.mdx", "y.mdx"], ["a.mdx"]) == 0.0
    assert reciprocal_rank([], ["a.mdx"]) == 0.0


def test_reciprocal_rank_duplicate_pages_do_not_shift_rank() -> None:
    assert reciprocal_rank(["a.mdx", "a.mdx", "b.mdx"], ["b.mdx"]) == 0.5


def test_score_ranking_uses_default_cutoffs() -> None:
    scores = score_ranking(
        ["a.mdx", "b.mdx", "c.mdx"],
        ["a.mdx", "c.mdx"],
    )

    assert scores == {
        "recall@1": 0.5,
        "recall@5": 1.0,
        "recall@10": 1.0,
        "mrr": 1.0,
    }


def test_aggregate_metrics_overall_and_by_language() -> None:
    records = [
        {
            "language": "en",
            "ranked_pages": ["a.mdx", "b.mdx"],
            "relevant_pages": ["b.mdx"],
        },
        {
            "language": "es",
            "ranked_pages": ["x.mdx"],
            "relevant_pages": ["a.mdx", "b.mdx"],
        },
    ]

    summary = aggregate_metrics(records, k_values=(1, 2))

    assert summary["overall"] == {
        "questions": 2,
        "recall@1": 0.0,
        "recall@2": 0.5,
        "mrr": 0.25,
    }
    assert summary["en"] == {
        "questions": 1,
        "recall@1": 0.0,
        "recall@2": 1.0,
        "mrr": 0.5,
    }
    assert summary["es"] == {
        "questions": 1,
        "recall@1": 0.0,
        "recall@2": 0.0,
        "mrr": 0.0,
    }


def test_aggregate_metrics_omits_absent_language_and_validates() -> None:
    summary = aggregate_metrics(
        [
            {
                "language": "en",
                "ranked_pages": ["a.mdx"],
                "relevant_pages": ["a.mdx"],
            }
        ]
    )

    assert list(summary) == ["overall", "en"]
    with pytest.raises(ValueError):
        aggregate_metrics([])
    with pytest.raises(ValueError):
        aggregate_metrics(
            [
                {
                    "language": "fr",
                    "ranked_pages": [],
                    "relevant_pages": ["a.mdx"],
                }
            ]
        )
    with pytest.raises(ValueError):
        aggregate_metrics([{"language": "en"}])


def test_latency_summary_median_and_p95() -> None:
    samples = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]

    summary = latency_summary(samples)

    assert summary == {
        "runs": 10,
        "median_ms": 55.0,
        "p95_ms": 100.0,
        "min_ms": 10.0,
        "max_ms": 100.0,
    }
    assert latency_summary([3.0, 1.0, 2.0])["median_ms"] == 2.0
    assert latency_summary([3.0, 1.0, 2.0])["p95_ms"] == 3.0


def test_latency_summary_validation() -> None:
    with pytest.raises(ValueError):
        latency_summary([])
    with pytest.raises(ValueError):
        latency_summary([1.0, -1.0])
    with pytest.raises(TypeError):
        latency_summary([True])  # type: ignore[list-item]

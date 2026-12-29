from __future__ import annotations

import math
from pathlib import Path

import pytest

from retrieval_stack.bm25 import BM25Index, BM25IndexError, ScoredChunk
from retrieval_stack.chunks import Chunk
from retrieval_stack.tokenize import TOKENIZER_ID


def _chunk(
    chunk_id: str,
    text: str,
    *,
    page_path: str | None = None,
    heading_path: tuple[str, ...] = (),
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        page_path=page_path or f"docs/{chunk_id}.mdx",
        heading_path=heading_path,
        text=text,
        start_offset=0,
        end_offset=len(text),
        chunker="fixed",
        config={"tokenizer": TOKENIZER_ID},
    )


def test_build_records_postings_lengths_and_document_frequencies() -> None:
    index = BM25Index.build(
        [
            _chunk("a", "apple apple banana"),
            _chunk("b", "banana cherry"),
            _chunk("c", "cherry cherry cherry"),
        ]
    )

    assert index.doc_count == 3
    assert index.doc_lengths == (3, 2, 3)
    assert index.avg_doc_length == pytest.approx(8 / 3)
    assert index.postings == {
        "apple": {0: 2},
        "banana": {0: 1, 1: 1},
        "cherry": {1: 1, 2: 3},
    }
    assert index.doc_freqs == {"apple": 1, "banana": 2, "cherry": 2}
    assert index.document_frequency("apple") == 1
    assert index.document_frequency("banana") == 2
    assert index.document_frequency("missing") == 0


def test_build_rejects_duplicate_chunk_ids_and_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="duplicate chunk_id"):
        BM25Index.build([_chunk("same", "one"), _chunk("same", "two")])

    with pytest.raises(TypeError, match="Chunk records"):
        BM25Index.build(["not a chunk"])  # type: ignore[list-item]

    for k1, b in (
        (-1.0, 0.75),
        (float("nan"), 0.75),
        (1.5, -0.1),
        (1.5, 1.1),
        (True, 0.75),
    ):
        with pytest.raises(ValueError):
            BM25Index.build([_chunk("a", "text")], k1=k1, b=b)


def test_search_matches_hand_computed_bm25_scores_and_order() -> None:
    index = BM25Index.build(
        [_chunk("d1", "alpha beta beta"), _chunk("d2", "beta gamma")],
        k1=1.5,
        b=0.75,
    )

    results = index.search("beta", top_k=5)

    idf = math.log(1 + (2 - 2 + 0.5) / (2 + 0.5))
    expected_d1 = idf * (2 * (1.5 + 1)) / (
        2 + 1.5 * (1 - 0.75 + 0.75 * 3 / 2.5)
    )
    expected_d2 = idf * (1 * (1.5 + 1)) / (
        1 + 1.5 * (1 - 0.75 + 0.75 * 2 / 2.5)
    )

    assert [result.chunk_id for result in results] == ["d1", "d2"]
    assert [isinstance(result, ScoredChunk) for result in results] == [True, True]
    assert results[0].score == pytest.approx(expected_d1)
    assert results[1].score == pytest.approx(expected_d2)
    assert results[0].score > results[1].score
    assert results[0].page_path == "docs/d1.mdx"
    assert results[0].text == "alpha beta beta"


def test_repeated_query_terms_add_their_contributions() -> None:
    index = BM25Index.build([_chunk("a", "beta gamma"), _chunk("b", "delta")])

    single = index.search("beta", top_k=5)
    repeated = index.search("beta beta", top_k=5)

    assert [result.chunk_id for result in repeated] == ["a"]
    assert repeated[0].score == pytest.approx(2 * single[0].score)


def test_search_returns_empty_for_oov_empty_and_punctuation_only_queries() -> None:
    index = BM25Index.build([_chunk("a", "alpha beta"), _chunk("b", "beta gamma")])

    assert index.search("unknown", top_k=5) == []
    assert index.search("", top_k=5) == []
    assert index.search("   ", top_k=5) == []
    assert index.search("!!! ¿¿¿ ...", top_k=5) == []

    with_oov = index.search("beta unknown", top_k=5)
    without_oov = index.search("beta", top_k=5)
    assert [result.chunk_id for result in with_oov] == [
        result.chunk_id for result in without_oov
    ]
    assert with_oov[0].score == pytest.approx(without_oov[0].score)


def test_search_handles_zero_token_documents_without_nan_or_division_errors() -> None:
    punctuation_only = BM25Index.build([_chunk("p", "!!! ???")])
    assert punctuation_only.doc_lengths == (0,)
    assert punctuation_only.avg_doc_length == 0.0
    assert punctuation_only.search("anything", top_k=5) == []

    mixed = BM25Index.build([_chunk("p", "!!!"), _chunk("a", "alpha")])
    results = mixed.search("alpha", top_k=5)
    assert [result.chunk_id for result in results] == ["a"]
    assert math.isfinite(results[0].score)


def test_search_handles_empty_index_and_top_k_validation() -> None:
    empty = BM25Index.build([])
    assert empty.doc_count == 0
    assert empty.avg_doc_length == 0.0
    assert empty.search("alpha", top_k=5) == []

    index = BM25Index.build([_chunk("a", "alpha beta")])
    assert index.search("alpha", top_k=0) == []
    with pytest.raises(ValueError, match="top_k"):
        index.search("alpha", top_k=-1)
    with pytest.raises(TypeError, match="top_k"):
        index.search("alpha", top_k=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="query"):
        index.search(None)  # type: ignore[arg-type]


def test_search_ties_break_by_chunk_id_and_ignore_input_order() -> None:
    chunks = [
        _chunk("z", "same text"),
        _chunk("a", "same text"),
        _chunk("m", "same text"),
    ]
    index = BM25Index.build(chunks)

    results = index.search("same", top_k=10)

    assert [result.chunk_id for result in results] == ["a", "m", "z"]
    assert len({result.score for result in results}) == 1
    assert results == index.search("same", top_k=10)
    assert [result.chunk_id for result in index.search("same", top_k=2)] == ["a", "m"]

    reversed_index = BM25Index.build(list(reversed(chunks)))
    assert [
        (result.chunk_id, result.score) for result in reversed_index.search("same", 10)
    ] == [(result.chunk_id, result.score) for result in results]


def test_search_tokenizes_queries_with_case_folding_and_accents() -> None:
    index = BM25Index.build(
        [_chunk("es", "La configuración de la caché del router")],
    )

    results = index.search("CONFIGURACIÓN CACHÉ", top_k=5)

    assert [result.chunk_id for result in results] == ["es"]
    assert results[0].score > 0


def test_save_and_load_round_trip_keeps_rankings_and_bytes(tmp_path: Path) -> None:
    index = BM25Index.build(
        [
            _chunk("a", "alpha beta beta", page_path="docs/a.mdx"),
            _chunk("b", "beta gamma", page_path="docs/b.mdx"),
            _chunk("c", "gamma delta delta", page_path="docs/c.mdx"),
            _chunk("d", "alpha delta", page_path="docs/d.mdx"),
        ],
        k1=1.2,
        b=0.6,
    )
    path = tmp_path / "bm25-index.json"

    index.save(path)
    loaded = BM25Index.load(path)
    same_path = tmp_path / "again.json"
    loaded.save(same_path)

    assert loaded.to_dict() == index.to_dict()
    assert path.read_text(encoding="utf-8") == same_path.read_text(encoding="utf-8")
    for query in ("beta", "alpha beta", "delta", "unknown", ""):
        assert [
            (result.chunk_id, result.score)
            for result in loaded.search(query, top_k=5)
        ] == [
            (result.chunk_id, result.score)
            for result in index.search(query, top_k=5)
        ]


def test_load_rejects_schema_tokenizer_and_data_mismatches() -> None:
    index = BM25Index.build([_chunk("a", "alpha beta")])

    bad_version = index.to_dict()
    bad_version["schema_version"] = 2
    with pytest.raises(BM25IndexError, match="schema_version"):
        BM25Index.from_dict(bad_version)

    bad_tokenizer = index.to_dict()
    bad_tokenizer["tokenizer"] = "other"
    with pytest.raises(BM25IndexError, match="tokenizer"):
        BM25Index.from_dict(bad_tokenizer)

    bad_doc_count = index.to_dict()
    bad_doc_count["doc_count"] = 2
    with pytest.raises(BM25IndexError, match="doc_count"):
        BM25Index.from_dict(bad_doc_count)

    bad_lengths = index.to_dict()
    bad_lengths["doc_lengths"] = [3]
    with pytest.raises(BM25IndexError, match="doc_lengths"):
        BM25Index.from_dict(bad_lengths)

    bad_postings = index.to_dict()
    bad_postings["postings"]["beta"][0][1] = 5
    with pytest.raises(BM25IndexError, match="postings"):
        BM25Index.from_dict(bad_postings)

    missing = index.to_dict()
    del missing["k1"]
    with pytest.raises(BM25IndexError, match="missing"):
        BM25Index.from_dict(missing)

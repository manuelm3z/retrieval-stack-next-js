from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import pytest

from retrieval_stack.embeddings import MODEL_ID, MODEL_REVISION
from retrieval_stack.evaluate import VARIANT_NAMES, evaluate
from retrieval_stack.rerank import (
    RERANKER_MODEL_ID,
    RERANKER_MODEL_REVISION,
)


class FakeEncoder:
    def encode(self, sentences, **kwargs):
        rows = []
        for text in sentences:
            rng = np.random.default_rng(zlib.crc32(text.encode("utf-8")))
            rows.append(rng.normal(size=8))
        return np.asarray(rows, dtype=np.float32)


class ConstantScorer:
    def predict(self, pairs, **kwargs):
        return [1.0 for _ in pairs]


class GammaScorer:
    """Prefer the passage containing the word 'gamma'."""

    def predict(self, pairs, **kwargs):
        return [
            10.0 if "gamma" in passage.lower() else 0.0
            for _, passage in pairs
        ]


def _write_corpus(root: Path) -> None:
    docs = root / "docs"
    docs.mkdir(parents=True)
    (docs / "alpha.mdx").write_text(
        "# Alpha\n\nAlpha guide covers installation and setup.\n",
        encoding="utf-8",
    )
    (docs / "beta.mdx").write_text(
        "# Beta\n\nBeta guide covers routing and layouts.\n",
        encoding="utf-8",
    )
    (docs / "gamma.mdx").write_text(
        "# Gamma\n\nGamma guide covers caching and deployment.\n",
        encoding="utf-8",
    )


def _write_questions(path: Path) -> None:
    records = [
        {
            "id": "q001",
            "query": "How do I install alpha setup?",
            "language": "en",
            "relevant_pages": ["docs/alpha.mdx"],
        },
        {
            "id": "q002",
            "query": "¿Cómo funciona el enrutamiento beta?",
            "language": "es",
            "relevant_pages": ["docs/beta.mdx"],
        },
    ]
    path.write_text(json.dumps(records), encoding="utf-8")


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    corpus_root = tmp_path / "corpus"
    _write_corpus(corpus_root)
    questions_path = tmp_path / "questions.json"
    _write_questions(questions_path)
    cache_dir = tmp_path / "cache"
    return corpus_root, questions_path, cache_dir


def test_evaluate_reports_all_variants_with_metrics_and_latency(
    tmp_path: Path,
) -> None:
    corpus_root, questions_path, cache_dir = _fixture(tmp_path)

    report = evaluate(
        corpus_root,
        questions_path,
        cache_dir=cache_dir,
        top_k=3,
        source_top_k=3,
        rerank_candidates=3,
        repeats=2,
        warmup=1,
        k_values=(1, 2),
        encoder=FakeEncoder(),
        reranker=ConstantScorer(),
    )

    assert report["schema_version"] == 1
    assert report["pipeline"] == "python_offline_cpu"
    assert report["corpus"] == {
        "revision": None,
        "chunks": report["corpus"]["chunks"],
        "pages": 3,
    }
    assert report["questions"]["count"] == 2
    assert report["questions"]["by_language"] == {"en": 1, "es": 1}
    assert report["dense"]["model_id"] == MODEL_ID
    assert report["dense"]["revision"] == MODEL_REVISION
    assert report["reranker"]["model_id"] == RERANKER_MODEL_ID
    assert report["reranker"]["revision"] == RERANKER_MODEL_REVISION
    assert report["reranker"]["candidates"] == 3
    assert report["evaluation"]["variants"] == list(VARIANT_NAMES)
    protocol = report["latency_protocol"]
    assert protocol["scope"] == "python_offline_cpu"
    assert protocol["warmup_runs_per_question"] == 1
    assert protocol["measured_runs_per_question"] == 2
    assert protocol["query_embedding_cache"] is False
    assert protocol["model_load_included"] is False
    assert protocol["model_load_ms"] == {}

    assert list(report["variants"]) == list(VARIANT_NAMES)
    for name in VARIANT_NAMES:
        section = report["variants"][name]
        assert section["latency_ms"]["runs"] == 4
        assert section["latency_ms"]["median_ms"] >= 0
        assert section["latency_ms"]["p95_ms"] >= section["latency_ms"]["median_ms"]
        for group in ("overall", "en", "es"):
            metrics = section["metrics"][group]
            assert metrics["questions"] == (2 if group == "overall" else 1)
            assert set(metrics) == {
                "questions",
                "recall@1",
                "recall@2",
                "mrr",
            }
            assert 0.0 <= metrics["recall@1"] <= 1.0
            assert 0.0 <= metrics["mrr"] <= 1.0
        assert [q["id"] for q in section["questions"]] == ["q001", "q002"]
        for question in section["questions"]:
            assert len(question["ranked_pages"]) <= 3
            assert len(question["ranked_pages"]) == len(
                set(question["ranked_pages"])
            )


def test_evaluate_is_reproducible_and_reranker_changes_ranking(
    tmp_path: Path,
) -> None:
    corpus_root, questions_path, cache_dir = _fixture(tmp_path)
    options = {
        "top_k": 3,
        "source_top_k": 3,
        "rerank_candidates": 3,
        "repeats": 1,
        "warmup": 0,
        "k_values": (1, 3),
    }

    first = evaluate(
        corpus_root,
        questions_path,
        cache_dir=cache_dir,
        encoder=FakeEncoder(),
        reranker=ConstantScorer(),
        **options,
    )
    second = evaluate(
        corpus_root,
        questions_path,
        cache_dir=cache_dir,
        encoder=FakeEncoder(),
        reranker=ConstantScorer(),
        **options,
    )

    for name in VARIANT_NAMES:
        assert first["variants"][name]["metrics"] == second["variants"][name]["metrics"]
        assert first["variants"][name]["questions"] == (
            second["variants"][name]["questions"]
        )

    preferred = evaluate(
        corpus_root,
        questions_path,
        cache_dir=cache_dir,
        encoder=FakeEncoder(),
        reranker=GammaScorer(),
        **options,
    )
    reranked = preferred["variants"]["rrf_rerank"]["questions"][0]
    constant_reranked = first["variants"]["rrf_rerank"]["questions"][0]
    assert reranked["ranked_pages"][0] == "docs/gamma.mdx"
    assert reranked["ranked_pages"] != constant_reranked["ranked_pages"]


def test_evaluate_validates_policy(tmp_path: Path) -> None:
    corpus_root, questions_path, cache_dir = _fixture(tmp_path)

    with pytest.raises(ValueError):
        evaluate(
            corpus_root,
            questions_path,
            cache_dir=cache_dir,
            top_k=0,
            encoder=FakeEncoder(),
            reranker=ConstantScorer(),
        )
    with pytest.raises(ValueError):
        evaluate(
            corpus_root,
            questions_path,
            cache_dir=cache_dir,
            top_k=10,
            rerank_candidates=5,
            encoder=FakeEncoder(),
            reranker=ConstantScorer(),
        )
    with pytest.raises(ValueError):
        evaluate(
            corpus_root,
            questions_path,
            cache_dir=cache_dir,
            rerank_candidates=51,
            encoder=FakeEncoder(),
            reranker=ConstantScorer(),
        )
    with pytest.raises(ValueError):
        evaluate(
            corpus_root,
            questions_path,
            cache_dir=cache_dir,
            repeats=0,
            encoder=FakeEncoder(),
            reranker=ConstantScorer(),
        )
    with pytest.raises(ValueError):
        evaluate(
            corpus_root,
            questions_path,
            cache_dir=cache_dir,
            warmup=-1,
            encoder=FakeEncoder(),
            reranker=ConstantScorer(),
        )
    with pytest.raises(TypeError):
        evaluate(
            corpus_root,
            questions_path,
            cache_dir=cache_dir,
            top_k="3",  # type: ignore[arg-type]
            encoder=FakeEncoder(),
            reranker=ConstantScorer(),
        )

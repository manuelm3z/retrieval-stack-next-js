from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .bm25 import DEFAULT_B, DEFAULT_K1, BM25Index, ScoredChunk
from .chunkers import (
    DEFAULT_CHUNK_SIZE_TOKENS,
    DEFAULT_OVERLAP_TOKENS,
    chunk_corpus,
)
from .corpus import CorpusError, read_corpus_revision
from .dense import DenseIndex
from .embeddings import (
    MODEL_ID,
    MODEL_REVISION,
    QUERY_PREFIX,
    Encoder,
    embed_texts,
)
from .fusion import DEFAULT_RRF_K, rrf
from .metrics import (
    DEFAULT_K_VALUES,
    aggregate_metrics,
    collapse_pages,
    latency_summary,
    score_ranking,
)
from .questions import load_questions
from .rerank import (
    MAX_CANDIDATES,
    MAX_SEQUENCE_LENGTH,
    RERANKER_MODEL_ID,
    RERANKER_MODEL_REVISION,
    PairScorer,
    load_reranker,
    rerank,
)

SCHEMA_VERSION = 1
DEFAULT_TOP_K = 10
DEFAULT_SOURCE_TOP_K = 20
DEFAULT_RERANK_CANDIDATES = 20
DEFAULT_WARMUP_RUNS = 1
DEFAULT_MEASURED_RUNS = 5
VARIANT_NAMES = ("bm25", "dense", "rrf", "rrf_rerank")
LATENCY_SCOPE = "python_offline_cpu"


def _validate_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _validate_non_negative_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _validate_policy(
    *,
    top_k: int,
    source_top_k: int,
    rerank_candidates: int,
    repeats: int,
    warmup: int,
) -> None:
    _validate_positive_int("top_k", top_k)
    _validate_positive_int("source_top_k", source_top_k)
    _validate_positive_int("rerank_candidates", rerank_candidates)
    _validate_positive_int("repeats", repeats)
    _validate_non_negative_int("warmup", warmup)
    if rerank_candidates > MAX_CANDIDATES:
        raise ValueError(
            f"rerank_candidates must be at most {MAX_CANDIDATES}, "
            f"got {rerank_candidates}"
        )
    if rerank_candidates < top_k:
        raise ValueError(
            f"rerank_candidates ({rerank_candidates}) must be at least "
            f"top_k ({top_k})"
        )


def _load_default_models(
    encoder: Encoder | None,
    reranker: PairScorer | None,
) -> tuple[Encoder, PairScorer, dict[str, float]]:
    load_ms: dict[str, float] = {}
    if encoder is None:
        from sentence_transformers import SentenceTransformer

        start = time.perf_counter()
        encoder = SentenceTransformer(
            MODEL_ID,
            revision=MODEL_REVISION,
            device="cpu",
        )
        load_ms["dense_encoder_ms"] = round(
            (time.perf_counter() - start) * 1000.0, 4
        )
    if reranker is None:
        start = time.perf_counter()
        reranker = load_reranker()
        load_ms["reranker_ms"] = round(
            (time.perf_counter() - start) * 1000.0, 4
        )
    return encoder, reranker, load_ms


def _dense_search(
    dense_index: DenseIndex,
    query: str,
    *,
    cache_dir: str | Path,
    encoder: Encoder,
    top_k: int,
) -> list[ScoredChunk]:
    vector = embed_texts(
        [query],
        dense_index.model_id,
        dense_index.revision,
        cache_dir,
        prefix=QUERY_PREFIX,
        cache=False,
        encoder=encoder,
    )[0]
    return dense_index.search(vector, top_k=top_k)


def _rank_variant(
    variant: str,
    query: str,
    *,
    bm25_index: BM25Index,
    dense_index: DenseIndex,
    cache_dir: str | Path,
    encoder: Encoder,
    reranker: PairScorer,
    source_top_k: int,
    rrf_k: float,
    top_k: int,
    rerank_candidates: int,
) -> list[ScoredChunk]:
    if variant == "bm25":
        return bm25_index.search(query, top_k=top_k)
    if variant == "dense":
        return _dense_search(
            dense_index,
            query,
            cache_dir=cache_dir,
            encoder=encoder,
            top_k=top_k,
        )

    bm25_hits = bm25_index.search(query, top_k=source_top_k)
    dense_hits = _dense_search(
        dense_index,
        query,
        cache_dir=cache_dir,
        encoder=encoder,
        top_k=source_top_k,
    )
    if variant == "rrf":
        return rrf([bm25_hits, dense_hits], k=rrf_k, top_k=top_k)
    if variant == "rrf_rerank":
        candidates = rrf([bm25_hits, dense_hits], k=rrf_k, top_k=rerank_candidates)
        return rerank(query, candidates, reranker, top_n=top_k)
    raise ValueError(f"unknown variant: {variant!r}")


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in ("numpy", "sentence-transformers", "torch", "transformers"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _hardware() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "packages": _package_versions(),
    }


def _corpus_revision(corpus_root: Path) -> str | None:
    revision_file = corpus_root.parent / "corpus-revision.txt"
    if not revision_file.is_file():
        return None
    try:
        return read_corpus_revision(revision_file)
    except CorpusError:
        return None


def _variant_sections(
    variant: str,
    *,
    questions: Sequence[Any],
    bm25_index: BM25Index,
    dense_index: DenseIndex,
    cache_dir: str | Path,
    encoder: Encoder,
    reranker: PairScorer,
    source_top_k: int,
    rrf_k: float,
    top_k: int,
    rerank_candidates: int,
    repeats: int,
    warmup: int,
    k_values: Sequence[int],
) -> dict[str, Any]:
    timings_ms: list[float] = []
    per_question: list[dict[str, Any]] = []
    for question in questions:
        for _ in range(warmup):
            _rank_variant(
                variant,
                question.query,
                bm25_index=bm25_index,
                dense_index=dense_index,
                cache_dir=cache_dir,
                encoder=encoder,
                reranker=reranker,
                source_top_k=source_top_k,
                rrf_k=rrf_k,
                top_k=top_k,
                rerank_candidates=rerank_candidates,
            )
        hits: list[ScoredChunk] = []
        for _ in range(repeats):
            start = time.perf_counter()
            hits = _rank_variant(
                variant,
                question.query,
                bm25_index=bm25_index,
                dense_index=dense_index,
                cache_dir=cache_dir,
                encoder=encoder,
                reranker=reranker,
                source_top_k=source_top_k,
                rrf_k=rrf_k,
                top_k=top_k,
                rerank_candidates=rerank_candidates,
            )
            timings_ms.append((time.perf_counter() - start) * 1000.0)
        ranked_pages = collapse_pages(hits)
        per_question.append(
            {
                "id": question.id,
                "language": question.language,
                "ranked_pages": ranked_pages,
                "relevant_pages": list(question.relevant_pages),
                "metrics": score_ranking(
                    ranked_pages,
                    question.relevant_pages,
                    k_values,
                ),
            }
        )

    return {
        "metrics": aggregate_metrics(per_question, k_values),
        "latency_ms": latency_summary(timings_ms),
        "questions": per_question,
    }


def evaluate(
    corpus_root: Path,
    questions_path: Path,
    *,
    cache_dir: str | Path,
    chunker: str = "fixed",
    chunk_size_tokens: int | None = None,
    overlap_tokens: int | None = None,
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
    source_top_k: int = DEFAULT_SOURCE_TOP_K,
    rrf_k: float = DEFAULT_RRF_K,
    top_k: int = DEFAULT_TOP_K,
    rerank_candidates: int = DEFAULT_RERANK_CANDIDATES,
    repeats: int = DEFAULT_MEASURED_RUNS,
    warmup: int = DEFAULT_WARMUP_RUNS,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    encoder: Encoder | None = None,
    reranker: PairScorer | None = None,
) -> dict[str, Any]:
    """Evaluate BM25, dense, RRF and RRF+reranker on one chunk snapshot."""
    corpus_root = Path(corpus_root)
    questions_path = Path(questions_path)
    _validate_policy(
        top_k=top_k,
        source_top_k=source_top_k,
        rerank_candidates=rerank_candidates,
        repeats=repeats,
        warmup=warmup,
    )
    cutoffs = tuple(k_values)
    if not cutoffs:
        raise ValueError("k_values must contain at least one cutoff")

    chunker_config: dict[str, Any] = {}
    if chunker == "fixed":
        chunker_config = {
            "chunk_size_tokens": (
                chunk_size_tokens
                if chunk_size_tokens is not None
                else DEFAULT_CHUNK_SIZE_TOKENS
            ),
            "overlap_tokens": (
                overlap_tokens
                if overlap_tokens is not None
                else DEFAULT_OVERLAP_TOKENS
            ),
        }

    chunks = chunk_corpus(corpus_root, chunker=chunker, **chunker_config)
    bm25_index = BM25Index.build(chunks, k1=k1, b=b)
    dense_index = DenseIndex.build(chunks, cache_dir=cache_dir, encoder=encoder)
    questions = load_questions(questions_path, corpus_root)

    encoder, reranker, model_load_ms = _load_default_models(encoder, reranker)

    variants: dict[str, Any] = {}
    for variant in VARIANT_NAMES:
        variants[variant] = _variant_sections(
            variant,
            questions=questions,
            bm25_index=bm25_index,
            dense_index=dense_index,
            cache_dir=cache_dir,
            encoder=encoder,
            reranker=reranker,
            source_top_k=source_top_k,
            rrf_k=rrf_k,
            top_k=top_k,
            rerank_candidates=rerank_candidates,
            repeats=repeats,
            warmup=warmup,
            k_values=cutoffs,
        )

    language_counts: dict[str, int] = {}
    for question in questions:
        language_counts[question.language] = (
            language_counts.get(question.language, 0) + 1
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "pipeline": "python_offline_cpu",
        "corpus": {
            "revision": _corpus_revision(corpus_root),
            "chunks": len(chunks),
            "pages": len({chunk.page_path for chunk in chunks}),
        },
        "questions": {
            "path": str(questions_path),
            "count": len(questions),
            "by_language": dict(sorted(language_counts.items())),
        },
        "chunker": chunker,
        "chunker_config": chunker_config,
        "bm25": {
            "k1": bm25_index.k1,
            "b": bm25_index.b,
            "tokenizer": bm25_index.tokenizer,
        },
        "dense": {
            "model_id": dense_index.model_id,
            "revision": dense_index.revision,
            "dimensions": dense_index.dimensions,
        },
        "rrf": {
            "k": float(rrf_k),
            "source_top_k": source_top_k,
        },
        "reranker": {
            "model_id": RERANKER_MODEL_ID,
            "revision": RERANKER_MODEL_REVISION,
            "max_sequence_length": MAX_SEQUENCE_LENGTH,
            "candidates": rerank_candidates,
            "top_n": top_k,
        },
        "evaluation": {
            "variants": list(VARIANT_NAMES),
            "top_k": top_k,
            "recall_k_values": list(cutoffs),
        },
        "latency_protocol": {
            "scope": LATENCY_SCOPE,
            "timer": "time.perf_counter",
            "warmup_runs_per_question": warmup,
            "measured_runs_per_question": repeats,
            "aggregation": (
                "median and nearest-rank p95 over every measured run of "
                "every question in the variant, including retrieval work, "
                "query encoding and fusion or reranking"
            ),
            "query_embedding_cache": False,
            "model_load_included": False,
            "model_load_ms": model_load_ms,
        },
        "hardware": _hardware(),
        "variants": variants,
    }


def main(argv: Sequence[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[3]
    default_questions = repo_root / "data" / "questions" / "questions.json"
    if not default_questions.exists():
        default_questions = (
            repo_root / "data" / "questions" / "questions.example.json"
        )

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate BM25, dense, RRF and RRF+reranker over the pinned corpus."
        )
    )
    parser.add_argument(
        "--corpus", type=Path, default=repo_root / "data" / "corpus"
    )
    parser.add_argument("--questions", type=Path, default=default_questions)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=repo_root / "pipeline" / ".cache" / "embeddings",
    )
    parser.add_argument("--chunker", choices=("fixed", "header"), default="fixed")
    parser.add_argument("--source-top-k", type=int, default=DEFAULT_SOURCE_TOP_K)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--rrf-k", type=float, default=DEFAULT_RRF_K)
    parser.add_argument(
        "--rerank-candidates", type=int, default=DEFAULT_RERANK_CANDIDATES
    )
    parser.add_argument("--repeats", type=int, default=DEFAULT_MEASURED_RUNS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP_RUNS)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--overlap", type=int, default=None)
    parser.add_argument("--k1", type=float, default=DEFAULT_K1)
    parser.add_argument("--b", type=float, default=DEFAULT_B)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    report = evaluate(
        args.corpus,
        args.questions,
        cache_dir=args.cache_dir,
        chunker=args.chunker,
        chunk_size_tokens=args.chunk_size,
        overlap_tokens=args.overlap,
        k1=args.k1,
        b=args.b,
        source_top_k=args.source_top_k,
        rrf_k=args.rrf_k,
        top_k=args.top_k,
        rerank_candidates=args.rerank_candidates,
        repeats=args.repeats,
        warmup=args.warmup,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

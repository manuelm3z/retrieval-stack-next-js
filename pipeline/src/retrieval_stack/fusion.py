from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .bm25 import DEFAULT_B, DEFAULT_K1, BM25Index, ScoredChunk
from .chunks import Chunk
from .dense import DenseIndex
from .embeddings import Encoder

DEFAULT_RRF_K = 60
DEFAULT_TOP_K = 20
SOURCE_NAMES = ("bm25", "dense")


def _validate_k(k: object) -> float:
    if isinstance(k, bool) or not isinstance(k, (int, float)):
        raise TypeError(f"k must be a number, got {type(k).__name__}")
    value = float(k)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"k must be a finite number >= 0, got {k!r}")
    return value


def _validate_top_k(top_k: object) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError(f"top_k must be an integer, got {type(top_k).__name__}")
    if top_k < 0:
        raise ValueError(f"top_k must be non-negative, got {top_k}")
    return top_k


def _normalize_rankings(rankings: object) -> list[list[ScoredChunk]]:
    if isinstance(rankings, (str, bytes)) or not isinstance(rankings, Iterable):
        raise TypeError(
            "rankings must be an iterable of rankings, "
            f"got {type(rankings).__name__}"
        )

    normalized: list[list[ScoredChunk]] = []
    for source_index, ranking in enumerate(rankings):
        if isinstance(ranking, (str, bytes)) or not isinstance(ranking, Iterable):
            raise TypeError(
                f"ranking {source_index} must be an iterable of ScoredChunk "
                f"records, got {type(ranking).__name__}"
            )
        seen: set[str] = set()
        deduped: list[ScoredChunk] = []
        for entry in ranking:
            if not isinstance(entry, ScoredChunk):
                raise TypeError(
                    f"ranking {source_index} must contain ScoredChunk records, "
                    f"got {type(entry).__name__}"
                )
            if entry.chunk_id in seen:
                continue
            seen.add(entry.chunk_id)
            deduped.append(entry)
        normalized.append(deduped)
    return normalized


@dataclass
class _FusedAccumulator:
    chunk: Chunk
    score: float
    ranks: list[int | None]


@dataclass(frozen=True)
class _FusedEntry:
    chunk: Chunk
    score: float
    source_ranks: tuple[int | None, ...]


def _fuse(
    rankings: object,
    *,
    k: object,
    top_k: object,
    normalized_sources: list[list[ScoredChunk]] | None = None,
) -> list[_FusedEntry]:
    k_value = _validate_k(k)
    limit = _validate_top_k(top_k)
    sources = (
        normalized_sources
        if normalized_sources is not None
        else _normalize_rankings(rankings)
    )
    if limit == 0 or not sources:
        return []

    accumulators: dict[str, _FusedAccumulator] = {}
    for source_index, source in enumerate(sources):
        for rank, scored in enumerate(source, start=1):
            accumulator = accumulators.get(scored.chunk_id)
            if accumulator is None:
                accumulator = _FusedAccumulator(
                    chunk=scored.chunk,
                    score=0.0,
                    ranks=[None] * len(sources),
                )
                accumulators[scored.chunk_id] = accumulator
            accumulator.score += 1.0 / (k_value + rank)
            accumulator.ranks[source_index] = rank

    ordered = sorted(
        accumulators.items(),
        key=lambda item: (-item[1].score, item[0]),
    )
    return [
        _FusedEntry(
            chunk=accumulator.chunk,
            score=accumulator.score,
            source_ranks=tuple(accumulator.ranks),
        )
        for _, accumulator in ordered[:limit]
    ]


def rrf(
    rankings: Iterable[Iterable[ScoredChunk]],
    k: float = DEFAULT_RRF_K,
    top_k: int = DEFAULT_TOP_K,
) -> list[ScoredChunk]:
    """Combine ranked lists with reciprocal rank fusion.

    Each source contributes ``1 / (k + rank)`` using 1-based ranks over its
    deduplicated entries. Equal fused scores break ties by ``chunk_id``
    ascending.
    """
    return [
        ScoredChunk(chunk=entry.chunk, score=entry.score)
        for entry in _fuse(rankings, k=k, top_k=top_k)
    ]


def rrf_trace(
    rankings: Iterable[Iterable[ScoredChunk]],
    *,
    source_names: Sequence[str] | None = None,
    k: float = DEFAULT_RRF_K,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    sources = _normalize_rankings(rankings)
    if source_names is None:
        names = tuple(f"source_{index}" for index in range(len(sources)))
    else:
        names = tuple(source_names)
        if len(names) != len(sources):
            raise ValueError(
                f"source_names must have {len(sources)} entries, got {len(names)}"
            )
        if any(not isinstance(name, str) or not name for name in names):
            raise ValueError("source_names must contain non-empty strings")
        if len(set(names)) != len(names):
            raise ValueError("source_names must be unique")

    entries = _fuse(
        sources,
        k=k,
        top_k=top_k,
        normalized_sources=sources,
    )
    return [
        {
            "rank": rank,
            "chunk_id": entry.chunk.chunk_id,
            "page_path": entry.chunk.page_path,
            "heading_path": list(entry.chunk.heading_path),
            "fused_score": entry.score,
            "source_ranks": {
                name: rank_value
                for name, rank_value in zip(names, entry.source_ranks)
            },
        }
        for rank, entry in enumerate(entries, start=1)
    ]


def _snippet(text: str, limit: int = 160) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3].rstrip() + "..."


def build_hybrid_report(
    corpus_root: Path,
    questions_path: Path,
    *,
    cache_dir: str | Path,
    chunker: str = "fixed",
    chunk_size_tokens: int | None = None,
    overlap_tokens: int | None = None,
    source_top_k: int = DEFAULT_TOP_K,
    k: float = DEFAULT_RRF_K,
    top_k: int = DEFAULT_TOP_K,
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
    encoder: Encoder | None = None,
) -> dict[str, Any]:
    from .chunkers import (
        DEFAULT_CHUNK_SIZE_TOKENS,
        DEFAULT_OVERLAP_TOKENS,
        chunk_corpus,
    )
    from .questions import load_questions

    corpus_root = Path(corpus_root)
    questions_path = Path(questions_path)
    k_value = _validate_k(k)
    source_top_k = _validate_top_k(source_top_k)
    top_k = _validate_top_k(top_k)

    options: dict[str, int] = {}
    if chunker == "fixed":
        options = {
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

    chunks = chunk_corpus(corpus_root, chunker=chunker, **options)
    bm25_index = BM25Index.build(chunks, k1=k1, b=b)
    dense_index = DenseIndex.build(
        chunks,
        cache_dir=cache_dir,
        encoder=encoder,
    )
    questions = load_questions(questions_path, corpus_root)

    results: list[dict[str, Any]] = []
    for question in questions:
        bm25_hits = bm25_index.search(question.query, top_k=source_top_k)
        dense_hits = dense_index.search_text(
            question.query,
            cache_dir=cache_dir,
            encoder=encoder,
            top_k=source_top_k,
        )
        fused = rrf([bm25_hits, dense_hits], k=k_value, top_k=top_k)
        trace = rrf_trace(
            [bm25_hits, dense_hits],
            source_names=SOURCE_NAMES,
            k=k_value,
            top_k=top_k,
        )
        results.append(
            {
                "id": question.id,
                "language": question.language,
                "query": question.query,
                "relevant_pages": list(question.relevant_pages),
                "trace": [
                    {
                        **entry,
                        "fused_score": round(entry["fused_score"], 6),
                        "relevant_page": entry["page_path"]
                        in question.relevant_pages,
                        "snippet": _snippet(hit.text),
                    }
                    for entry, hit in zip(trace, fused, strict=True)
                ],
            }
        )

    return {
        "corpus": {
            "chunks": len(chunks),
            "pages": len({chunk.page_path for chunk in chunks}),
        },
        "chunker": chunker,
        "chunker_config": options,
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
            "k": k_value,
            "source_top_k": source_top_k,
            "top_k": top_k,
            "sources": list(SOURCE_NAMES),
        },
        "questions": str(questions_path),
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[3]
    default_questions = repo_root / "data" / "questions" / "questions.json"
    if not default_questions.exists():
        default_questions = (
            repo_root / "data" / "questions" / "questions.example.json"
        )

    parser = argparse.ArgumentParser(
        description="Run BM25 + dense RRF hybrid retrieval over the pinned corpus."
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
    parser.add_argument("--source-top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--rrf-k", type=float, default=DEFAULT_RRF_K)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--overlap", type=int, default=None)
    parser.add_argument("--k1", type=float, default=DEFAULT_K1)
    parser.add_argument("--b", type=float, default=DEFAULT_B)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    report = build_hybrid_report(
        args.corpus,
        args.questions,
        cache_dir=args.cache_dir,
        chunker=args.chunker,
        chunk_size_tokens=args.chunk_size,
        overlap_tokens=args.overlap,
        source_top_k=args.source_top_k,
        k=args.rrf_k,
        top_k=args.top_k,
        k1=args.k1,
        b=args.b,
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

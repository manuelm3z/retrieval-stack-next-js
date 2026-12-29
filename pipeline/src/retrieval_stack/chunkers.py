from __future__ import annotations

import argparse
import bisect
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .chunks import (
    Chunk,
    body_start_offset,
    parse_headings,
)
from .corpus import list_mdx_files
from .questions import load_questions
from .tokenize import TOKENIZER_ID, tokenize, tokenize_with_offsets

DEFAULT_CHUNK_SIZE_TOKENS = 160
DEFAULT_OVERLAP_TOKENS = 32
DEFAULT_HEADING_LEVELS = list(range(1, 7))


def _chunk_id(page_path: str, chunker: str, ordinal: int) -> str:
    return f"{page_path}::{chunker}::{ordinal:04d}"


def _header_config() -> dict[str, Any]:
    return {
        "heading_levels": list(DEFAULT_HEADING_LEVELS),
        "include_heading_line": True,
        "tokenizer": TOKENIZER_ID,
    }


def chunk_fixed(
    page_path: str,
    text: str,
    *,
    chunk_size_tokens: int = DEFAULT_CHUNK_SIZE_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[Chunk]:
    if chunk_size_tokens <= 0:
        raise ValueError(
            f"chunk_size_tokens must be positive, got {chunk_size_tokens}"
        )
    if overlap_tokens < 0:
        raise ValueError(f"overlap_tokens must be non-negative, got {overlap_tokens}")
    if overlap_tokens >= chunk_size_tokens:
        raise ValueError(
            f"overlap_tokens ({overlap_tokens}) must be less than "
            f"chunk_size_tokens ({chunk_size_tokens})"
        )

    body_start = body_start_offset(text)
    tokens = [
        token
        for token in tokenize_with_offsets(text)
        if token.start >= body_start
    ]
    if not tokens:
        return []

    headings = parse_headings(text)
    heading_offsets = [heading.start_offset for heading in headings]

    def active_heading_path(offset: int) -> tuple[str, ...]:
        index = bisect.bisect_right(heading_offsets, offset) - 1
        if index < 0:
            return ()
        return headings[index].path

    config = {
        "chunk_size_tokens": chunk_size_tokens,
        "overlap_tokens": overlap_tokens,
        "tokenizer": TOKENIZER_ID,
    }

    chunks: list[Chunk] = []
    step = chunk_size_tokens - overlap_tokens
    start = 0
    ordinal = 0
    while start < len(tokens):
        end = min(start + chunk_size_tokens, len(tokens))
        start_offset = tokens[start].start
        end_offset = tokens[end - 1].end
        chunks.append(
            Chunk(
                chunk_id=_chunk_id(page_path, "fixed", ordinal),
                page_path=page_path,
                heading_path=active_heading_path(start_offset),
                text=text[start_offset:end_offset],
                start_offset=start_offset,
                end_offset=end_offset,
                chunker="fixed",
                config=config,
            )
        )
        ordinal += 1
        if end == len(tokens):
            break
        start += step
    return chunks


def chunk_header(page_path: str, text: str) -> list[Chunk]:
    body_start = body_start_offset(text)
    headings = parse_headings(text)
    config = _header_config()

    boundaries: list[tuple[int, int, tuple[str, ...]]] = []
    first_heading_offset = headings[0].start_offset if headings else len(text)
    if body_start < first_heading_offset:
        boundaries.append((body_start, first_heading_offset, ()))
    for index, heading in enumerate(headings):
        end = (
            headings[index + 1].start_offset
            if index + 1 < len(headings)
            else len(text)
        )
        boundaries.append((heading.start_offset, end, heading.path))

    chunks: list[Chunk] = []
    ordinal = 0
    for start, end, heading_path in boundaries:
        raw = text[start:end]
        trimmed = raw.strip()
        if not trimmed:
            continue
        leading = len(raw) - len(raw.lstrip())
        start_offset = start + leading
        end_offset = start_offset + len(trimmed)
        chunks.append(
            Chunk(
                chunk_id=_chunk_id(page_path, "header", ordinal),
                page_path=page_path,
                heading_path=heading_path,
                text=trimmed,
                start_offset=start_offset,
                end_offset=end_offset,
                chunker="header",
                config=config,
            )
        )
        ordinal += 1
    return chunks


def chunk_page(
    page_path: str,
    text: str,
    *,
    chunker: str = "fixed",
    **options: Any,
) -> list[Chunk]:
    if chunker == "fixed":
        return chunk_fixed(page_path, text, **options)
    if chunker == "header":
        if options:
            unexpected = ", ".join(sorted(options))
            raise ValueError(f"header chunker does not accept options: {unexpected}")
        return chunk_header(page_path, text)
    raise ValueError(
        f"unknown chunker: {chunker!r} (expected 'fixed' or 'header')"
    )


def chunk_corpus(
    corpus_root: Path,
    *,
    chunker: str = "fixed",
    **options: Any,
) -> list[Chunk]:
    root = Path(corpus_root)
    chunks: list[Chunk] = []
    for relative_path in list_mdx_files(root):
        page_path = relative_path.as_posix()
        text = (root / relative_path).read_text(encoding="utf-8")
        chunks.extend(chunk_page(page_path, text, chunker=chunker, **options))
    return chunks


def _nearest_rank(sorted_values: list[int], quantile: float) -> int:
    if not sorted_values:
        return 0
    index = max(0, math.ceil(quantile * len(sorted_values)) - 1)
    return sorted_values[index]


def _median(values: list[int]) -> float | int:
    if not values:
        return 0.0
    return statistics.median(values)


def summarize_chunks(
    chunks: list[Chunk], page_paths: Sequence[str] | None = None
) -> dict[str, Any]:
    chunks_per_page: dict[str, int] = {}
    for chunk in chunks:
        chunks_per_page[chunk.page_path] = chunks_per_page.get(chunk.page_path, 0) + 1

    token_counts = [len(tokenize(chunk.text)) for chunk in chunks]
    sorted_tokens = sorted(token_counts)

    def bucket(count: int) -> str:
        if count == 0:
            return "0"
        if count <= 32:
            return "1-32"
        if count <= 128:
            return "33-128"
        if count <= 256:
            return "129-256"
        if count <= 512:
            return "257-512"
        return "513+"

    buckets = {"0": 0, "1-32": 0, "33-128": 0, "129-256": 0, "257-512": 0, "513+": 0}
    for count in token_counts:
        buckets[bucket(count)] += 1

    reported_pages = (
        sorted(set(page_paths)) if page_paths is not None else sorted(chunks_per_page)
    )
    page_counts = [chunks_per_page.get(page, 0) for page in reported_pages]

    pages_without_chunks = (
        []
        if page_paths is None
        else sorted(page for page in reported_pages if chunks_per_page.get(page, 0) == 0)
    )

    return {
        "chunk_count": len(chunks),
        "page_count": len(chunks_per_page),
        "pages_without_chunks": pages_without_chunks,
        "token_counts": {
            "min": sorted_tokens[0] if sorted_tokens else 0,
            "p25": _nearest_rank(sorted_tokens, 0.25),
            "median": _median(sorted_tokens),
            "p75": _nearest_rank(sorted_tokens, 0.75),
            "p90": _nearest_rank(sorted_tokens, 0.90),
            "max": sorted_tokens[-1] if sorted_tokens else 0,
            "mean": round(statistics.fmean(sorted_tokens), 2) if sorted_tokens else 0.0,
        },
        "token_buckets": buckets,
        "chunks_per_page": {
            "min": min(page_counts) if page_counts else 0,
            "median": _median(page_counts),
            "max": max(page_counts) if page_counts else 0,
        },
    }


def build_chunk_report(
    corpus_root: Path,
    questions_path: Path,
    *,
    fixed_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    corpus_root = Path(corpus_root)
    questions_path = Path(questions_path)
    fixed_options = dict(fixed_options or {})

    page_paths = [path.as_posix() for path in list_mdx_files(corpus_root)]
    questions = load_questions(questions_path, corpus_root)
    relevant_pages = sorted(
        {page for question in questions for page in question.relevant_pages}
    )

    fixed_chunks = chunk_corpus(corpus_root, chunker="fixed", **fixed_options)
    header_chunks = chunk_corpus(corpus_root, chunker="header")

    fixed_size = fixed_options.get(
        "chunk_size_tokens", DEFAULT_CHUNK_SIZE_TOKENS
    )
    fixed_overlap = fixed_options.get(
        "overlap_tokens", DEFAULT_OVERLAP_TOKENS
    )
    fixed_config = {
        "chunk_size_tokens": fixed_size,
        "overlap_tokens": fixed_overlap,
        "tokenizer": TOKENIZER_ID,
    }

    def counts_for_pages(chunks: list[Chunk]) -> dict[str, int]:
        counts = {page: 0 for page in relevant_pages}
        for chunk in chunks:
            if chunk.page_path in counts:
                counts[chunk.page_path] += 1
        return counts

    fixed_page_counts = counts_for_pages(fixed_chunks)
    header_page_counts = counts_for_pages(header_chunks)

    return {
        "corpus": {"pages": len(page_paths)},
        "chunkers": {
            "fixed": {
                "config": fixed_config,
                "summary": summarize_chunks(fixed_chunks, page_paths=page_paths),
            },
            "header": {
                "config": _header_config(),
                "summary": summarize_chunks(header_chunks, page_paths=page_paths),
            },
        },
        "evaluation": {
            "source": str(questions_path),
            "question_count": len(questions),
            "relevant_page_count": len(relevant_pages),
            "pages": {
                page: {
                    "fixed": fixed_page_counts[page],
                    "header": header_page_counts[page],
                }
                for page in relevant_pages
            },
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[3]
    default_questions = repo_root / "data" / "questions" / "questions.json"
    if not default_questions.exists():
        default_questions = repo_root / "data" / "questions" / "questions.example.json"

    parser = argparse.ArgumentParser(
        description="Compare fixed and header chunkers over the pinned corpus."
    )
    parser.add_argument(
        "--corpus", type=Path, default=repo_root / "data" / "corpus"
    )
    parser.add_argument("--questions", type=Path, default=default_questions)
    parser.add_argument(
        "--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE_TOKENS
    )
    parser.add_argument(
        "--overlap", type=int, default=DEFAULT_OVERLAP_TOKENS
    )
    args = parser.parse_args(argv)

    report = build_chunk_report(
        args.corpus,
        args.questions,
        fixed_options={
            "chunk_size_tokens": args.chunk_size,
            "overlap_tokens": args.overlap,
        },
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

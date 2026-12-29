from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .chunks import Chunk
from .tokenize import TOKENIZER_ID, tokenize

SCHEMA_VERSION = 1
DEFAULT_K1 = 1.5
DEFAULT_B = 0.75
DEFAULT_TOP_K = 10

_REQUIRED_FIELDS = (
    "schema_version",
    "tokenizer",
    "k1",
    "b",
    "doc_count",
    "avg_doc_length",
    "doc_lengths",
    "chunks",
    "postings",
)


class BM25IndexError(ValueError):
    """Raised when a serialized BM25 index is invalid or inconsistent."""


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_parameters(k1: float, b: float) -> None:
    if not _is_number(k1) or not math.isfinite(k1) or k1 < 0:
        raise ValueError(f"k1 must be a finite number >= 0, got {k1!r}")
    if not _is_number(b) or not math.isfinite(b) or not 0 <= b <= 1:
        raise ValueError(f"b must be a finite number between 0 and 1, got {b!r}")


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    @property
    def page_path(self) -> str:
        return self.chunk.page_path

    @property
    def text(self) -> str:
        return self.chunk.text


class BM25Index:
    """In-memory BM25 inverted index over chunk records."""

    def __init__(
        self,
        chunks: Iterable[Chunk],
        *,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
    ) -> None:
        _validate_parameters(k1, b)

        chunk_tuple = tuple(chunks)
        seen_ids: set[str] = set()
        for chunk in chunk_tuple:
            if not isinstance(chunk, Chunk):
                raise TypeError(
                    "chunks must contain Chunk records, "
                    f"got {type(chunk).__name__}"
                )
            if chunk.chunk_id in seen_ids:
                raise ValueError(f"duplicate chunk_id: {chunk.chunk_id!r}")
            seen_ids.add(chunk.chunk_id)

        self.chunks: tuple[Chunk, ...] = chunk_tuple
        self.k1: float = float(k1)
        self.b: float = float(b)
        self.tokenizer: str = TOKENIZER_ID
        self.doc_count: int = len(chunk_tuple)

        doc_lengths: list[int] = []
        term_frequencies: list[Counter[str]] = []
        for chunk in chunk_tuple:
            tokens = tokenize(chunk.text)
            doc_lengths.append(len(tokens))
            term_frequencies.append(Counter(tokens))

        self.doc_lengths: tuple[int, ...] = tuple(doc_lengths)
        total_tokens = sum(doc_lengths)
        self.avg_doc_length: float = (
            total_tokens / self.doc_count if self.doc_count else 0.0
        )

        grouped: dict[str, dict[int, int]] = {}
        for doc_index, counts in enumerate(term_frequencies):
            for term in sorted(counts):
                grouped.setdefault(term, {})[doc_index] = counts[term]
        self.postings: dict[str, dict[int, int]] = {
            term: grouped[term] for term in sorted(grouped)
        }
        self.doc_freqs: dict[str, int] = {
            term: len(docs) for term, docs in self.postings.items()
        }

    @classmethod
    def build(
        cls,
        chunks: Iterable[Chunk],
        *,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
    ) -> "BM25Index":
        return cls(chunks, k1=k1, b=b)

    def document_frequency(self, term: str) -> int:
        return self.doc_freqs.get(term, 0)

    def _idf(self, document_frequency: int) -> float:
        return math.log(
            1.0
            + (self.doc_count - document_frequency + 0.5)
            / (document_frequency + 0.5)
        )

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[ScoredChunk]:
        if not isinstance(query, str):
            raise TypeError(f"query must be a string, got {type(query).__name__}")
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError(f"top_k must be an integer, got {type(top_k).__name__}")
        if top_k < 0:
            raise ValueError(f"top_k must be non-negative, got {top_k}")
        if top_k == 0 or self.doc_count == 0 or self.avg_doc_length == 0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores: dict[int, float] = {}
        for term in query_tokens:
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self._idf(self.doc_freqs[term])
            for doc_index, term_frequency in postings.items():
                doc_length = self.doc_lengths[doc_index]
                denominator = term_frequency + self.k1 * (
                    1.0
                    - self.b
                    + self.b * doc_length / self.avg_doc_length
                )
                contribution = (
                    idf
                    * term_frequency
                    * (self.k1 + 1.0)
                    / denominator
                )
                scores[doc_index] = scores.get(doc_index, 0.0) + contribution

        ranked = sorted(
            scores.items(),
            key=lambda item: (-item[1], self.chunks[item[0]].chunk_id),
        )
        return [
            ScoredChunk(chunk=self.chunks[doc_index], score=score)
            for doc_index, score in ranked[:top_k]
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "tokenizer": self.tokenizer,
            "k1": self.k1,
            "b": self.b,
            "doc_count": self.doc_count,
            "avg_doc_length": self.avg_doc_length,
            "doc_lengths": list(self.doc_lengths),
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "postings": {
                term: [
                    [doc_index, term_frequency]
                    for doc_index, term_frequency in sorted(docs.items())
                ]
                for term, docs in sorted(self.postings.items())
            },
        }

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "BM25Index":
        if not isinstance(record, Mapping):
            raise BM25IndexError(
                f"BM25 index must be an object, got {type(record).__name__}"
            )
        for field in _REQUIRED_FIELDS:
            if field not in record:
                raise BM25IndexError(f"BM25 index field {field!r}: missing")
        for field in sorted(set(record) - set(_REQUIRED_FIELDS)):
            raise BM25IndexError(f"BM25 index field {field!r}: unexpected")

        schema_version = record["schema_version"]
        if (
            isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version != SCHEMA_VERSION
        ):
            raise BM25IndexError(
                "BM25 index schema_version: expected "
                f"{SCHEMA_VERSION}, got {schema_version!r}"
            )
        if record["tokenizer"] != TOKENIZER_ID:
            raise BM25IndexError(
                f"BM25 index tokenizer: expected {TOKENIZER_ID!r}, "
                f"got {record['tokenizer']!r}"
            )

        k1 = record["k1"]
        b = record["b"]
        try:
            _validate_parameters(k1, b)
        except ValueError as exc:
            raise BM25IndexError(f"BM25 index parameter: {exc}") from exc

        chunks_raw = record["chunks"]
        if not isinstance(chunks_raw, list):
            raise BM25IndexError("BM25 index field 'chunks': must be a list")
        chunks = [Chunk.from_dict(item) for item in chunks_raw]

        try:
            index = cls(chunks, k1=k1, b=b)
        except (TypeError, ValueError) as exc:
            raise BM25IndexError(f"BM25 index chunks: {exc}") from exc

        doc_count = record["doc_count"]
        if (
            isinstance(doc_count, bool)
            or not isinstance(doc_count, int)
            or doc_count != index.doc_count
        ):
            raise BM25IndexError(
                f"BM25 index field 'doc_count': expected {index.doc_count}, "
                f"got {doc_count!r}"
            )

        doc_lengths = record["doc_lengths"]
        if not isinstance(doc_lengths, list) or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in doc_lengths
        ):
            raise BM25IndexError(
                "BM25 index field 'doc_lengths': must be a list of "
                "non-negative integers"
            )
        if tuple(doc_lengths) != index.doc_lengths:
            raise BM25IndexError(
                "BM25 index field 'doc_lengths': does not match chunk tokens"
            )

        avg_doc_length = record["avg_doc_length"]
        if not _is_number(avg_doc_length) or not math.isfinite(avg_doc_length):
            raise BM25IndexError(
                "BM25 index field 'avg_doc_length': must be a finite number"
            )
        if not math.isclose(
            avg_doc_length, index.avg_doc_length, rel_tol=0.0, abs_tol=1e-9
        ):
            raise BM25IndexError(
                "BM25 index field 'avg_doc_length': does not match chunks"
            )

        postings_raw = record["postings"]
        if not isinstance(postings_raw, Mapping):
            raise BM25IndexError("BM25 index field 'postings': must be an object")
        parsed_postings: dict[str, dict[int, int]] = {}
        for term, entries in postings_raw.items():
            if not isinstance(term, str) or not term:
                raise BM25IndexError(
                    "BM25 index field 'postings': keys must be non-empty strings"
                )
            if not isinstance(entries, list):
                raise BM25IndexError(
                    f"BM25 index postings[{term!r}]: must be a list of pairs"
                )
            parsed_docs: dict[int, int] = {}
            for entry in entries:
                if (
                    not isinstance(entry, list)
                    or len(entry) != 2
                    or isinstance(entry[0], bool)
                    or not isinstance(entry[0], int)
                    or isinstance(entry[1], bool)
                    or not isinstance(entry[1], int)
                    or entry[1] <= 0
                ):
                    raise BM25IndexError(
                        f"BM25 index postings[{term!r}]: invalid posting {entry!r}"
                    )
                doc_index, term_frequency = entry
                if not 0 <= doc_index < index.doc_count:
                    raise BM25IndexError(
                        f"BM25 index postings[{term!r}]: doc index "
                        f"{doc_index} is out of range"
                    )
                if doc_index in parsed_docs:
                    raise BM25IndexError(
                        f"BM25 index postings[{term!r}]: duplicate doc index "
                        f"{doc_index}"
                    )
                parsed_docs[doc_index] = term_frequency
            parsed_postings[term] = parsed_docs

        if parsed_postings != index.postings:
            raise BM25IndexError(
                "BM25 index field 'postings': does not match chunk tokens"
            )

        return index

    def save(self, path: Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            _dump_json(self.to_dict()),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        return cls.from_dict(_load_json(Path(path)))


def _dump_json(record: Mapping[str, Any]) -> str:
    return json.dumps(record, indent=2, ensure_ascii=False) + "\n"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _snippet(text: str, limit: int = 160) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3].rstrip() + "..."


def baseline_report(
    corpus_root: Path,
    questions_path: Path,
    *,
    chunker: str = "fixed",
    top_k: int = 5,
    chunk_size_tokens: int | None = None,
    overlap_tokens: int | None = None,
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
) -> dict[str, Any]:
    from .chunkers import (
        DEFAULT_CHUNK_SIZE_TOKENS,
        DEFAULT_OVERLAP_TOKENS,
        chunk_corpus,
    )
    from .questions import load_questions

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
    index = BM25Index.build(chunks, k1=k1, b=b)
    questions = load_questions(questions_path, corpus_root)

    results: list[dict[str, Any]] = []
    for question in questions:
        hits = index.search(question.query, top_k=top_k)
        results.append(
            {
                "id": question.id,
                "language": question.language,
                "query": question.query,
                "relevant_pages": list(question.relevant_pages),
                "results": [
                    {
                        "rank": rank,
                        "chunk_id": hit.chunk_id,
                        "page_path": hit.page_path,
                        "score": round(hit.score, 6),
                        "heading_path": list(hit.chunk.heading_path),
                        "relevant_page": hit.page_path in question.relevant_pages,
                        "snippet": _snippet(hit.text),
                    }
                    for rank, hit in enumerate(hits, start=1)
                ],
            }
        )

    return {
        "chunker": chunker,
        "chunker_config": options,
        "k1": index.k1,
        "b": index.b,
        "tokenizer": index.tokenizer,
        "top_k": top_k,
        "corpus": {
            "chunks": index.doc_count,
            "pages": len({chunk.page_path for chunk in chunks}),
        },
        "questions": str(questions_path),
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[3]
    default_questions = repo_root / "data" / "questions" / "questions.json"
    if not default_questions.exists():
        default_questions = repo_root / "data" / "questions" / "questions.example.json"

    parser = argparse.ArgumentParser(
        description="Run a BM25 baseline retrieval sample over the pinned corpus."
    )
    parser.add_argument(
        "--corpus", type=Path, default=repo_root / "data" / "corpus"
    )
    parser.add_argument("--questions", type=Path, default=default_questions)
    parser.add_argument("--chunker", choices=("fixed", "header"), default="fixed")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--overlap", type=int, default=None)
    parser.add_argument("--k1", type=float, default=DEFAULT_K1)
    parser.add_argument("--b", type=float, default=DEFAULT_B)
    args = parser.parse_args(argv)

    report = baseline_report(
        args.corpus,
        args.questions,
        chunker=args.chunker,
        top_k=args.top_k,
        chunk_size_tokens=args.chunk_size,
        overlap_tokens=args.overlap,
        k1=args.k1,
        b=args.b,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

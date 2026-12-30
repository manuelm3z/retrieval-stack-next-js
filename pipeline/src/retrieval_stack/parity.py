from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .bm25 import BM25Index, ScoredChunk
from .chunks import Chunk
from .dense import DenseIndex
from .fusion import rrf
from .tokenize import tokenize

SCHEMA_VERSION = 1


def _chunk(chunk_id: str, page_path: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        page_path=page_path,
        heading_path=("Fixture",),
        text=text,
        start_offset=0,
        end_offset=len(text),
        chunker="fixed",
        config={},
    )


def _chunk_record(chunk: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "page_path": chunk.page_path,
        "heading_path": list(chunk.heading_path),
        "text": chunk.text,
    }


TOKENIZE_CASES = (
    "Hello, WORLD!",
    "¿Cómo estás? ¡Sí!",
    "",
    "   ...   ",
    "cafe\u0301 vs café",
    "ﬁle",
    "naïve résumé",
    "next.js 16.0",
    "日本語 テスト",
    "🚀 rocket",
    "A_B-C",
)


def _bm25_fixture() -> dict[str, Any]:
    chunks = [
        _chunk(
            "docs/a.mdx::fixed::0000",
            "docs/a.mdx",
            "Next.js installation guide. Install with npm.",
        ),
        _chunk(
            "docs/b.mdx::fixed::0000",
            "docs/b.mdx",
            "Caching and revalidation in Next.js. Use use cache.",
        ),
        _chunk(
            "docs/c.mdx::fixed::0000",
            "docs/c.mdx",
            "Routing with the App Router. Setup a page route.",
        ),
        _chunk(
            "docs/d.mdx::fixed::0000",
            "docs/d.mdx",
            "Café crème and naïve résumé — setup.",
        ),
        # Deliberately out of chunk_id order to check deterministic ties.
        _chunk("docs/f.mdx::fixed::0000", "docs/f.mdx", "omega content"),
        _chunk("docs/e.mdx::fixed::0000", "docs/e.mdx", "omega content"),
    ]
    index = BM25Index.build(chunks)
    queries = (
        ("install next.js", 5),
        ("SETUP", 10),
        ("café", 5),
        ("omega", 5),
        ("", 5),
        ("zzzunknownzzz", 5),
        ("install", 0),
    )
    results = []
    for query, top_k in queries:
        hits = index.search(query, top_k=top_k)
        results.append(
            {
                "query": query,
                "top_k": top_k,
                "expected": [
                    {"chunk_id": hit.chunk_id, "score": hit.score} for hit in hits
                ],
            }
        )
    return {
        "k1": index.k1,
        "b": index.b,
        "tokenizer": index.tokenizer,
        "chunks": [_chunk_record(chunk) for chunk in chunks],
        "queries": results,
    }


def _rrf_fixture(chunks: list[Chunk]) -> dict[str, Any]:
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    ids = list(by_id)
    first = [
        ScoredChunk(chunk=by_id[ids[0]], score=5.0),
        ScoredChunk(chunk=by_id[ids[1]], score=4.0),
        ScoredChunk(chunk=by_id[ids[1]], score=3.0),
        ScoredChunk(chunk=by_id[ids[2]], score=2.0),
    ]
    second = [
        ScoredChunk(chunk=by_id[ids[2]], score=9.0),
        ScoredChunk(chunk=by_id[ids[0]], score=8.0),
        ScoredChunk(chunk=by_id[ids[3]], score=7.0),
        ScoredChunk(chunk=by_id[ids[4]], score=6.0),
    ]
    fused = rrf([first, second], k=60, top_k=10)
    rankings = [first, second]
    return {
        "k": 60.0,
        "top_k": 10,
        "chunks": [_chunk_record(chunk) for chunk in chunks],
        "rankings": [
            [
                {"chunk_id": item.chunk_id, "score": item.score}
                for item in ranking
            ]
            for ranking in rankings
        ],
        "expected": [
            {"chunk_id": hit.chunk_id, "score": hit.score} for hit in fused
        ],
    }


def _dense_fixture() -> dict[str, Any]:
    chunks = [
        _chunk("docs/d2.mdx::fixed::0000", "docs/d2.mdx", "second axis"),
        _chunk("docs/d1.mdx::fixed::0000", "docs/d1.mdx", "also second axis"),
        _chunk("docs/d0.mdx::fixed::0000", "docs/d0.mdx", "first axis"),
        _chunk("docs/d3.mdx::fixed::0000", "docs/d3.mdx", "diagonal"),
        _chunk("docs/d4.mdx::fixed::0000", "docs/d4.mdx", "zero vector row"),
    ]
    raw_vectors = np.asarray(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.6, 0.8, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    index = DenseIndex(chunks, raw_vectors)
    queries = (
        ([1.0, 0.0, 0.0, 0.0], 3),
        ([0.0, 1.0, 0.0, 0.0], 3),
        ([0.0, 0.0, 0.0, 0.0], 3),
        ([0.0, 0.0, 0.0, 1.0], 5),
    )
    results = []
    for vector, top_k in queries:
        hits = index.search(np.asarray(vector, dtype=np.float64), top_k=top_k)
        results.append(
            {
                "query_vector": vector,
                "top_k": top_k,
                "expected": [
                    {"chunk_id": hit.chunk_id, "score": hit.score} for hit in hits
                ],
            }
        )
    return {
        "tolerance": 1e-6,
        "chunks": [_chunk_record(chunk) for chunk in chunks],
        "vectors": [[float(value) for value in row] for row in index.vectors],
        "queries": results,
    }


def build_parity_fixture() -> dict[str, Any]:
    bm25 = _bm25_fixture()
    chunks = [
        _chunk(record["chunk_id"], record["page_path"], record["text"])
        for record in bm25["chunks"]
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "tokenize": {
            "cases": [
                {"input": text, "tokens": tokenize(text)}
                for text in TOKENIZE_CASES
            ]
        },
        "bm25": bm25,
        "rrf": _rrf_fixture(chunks),
        "dense": _dense_fixture(),
    }


def write_parity_fixture(path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(build_parity_fixture(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target


def main(argv: Sequence[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="Write the shared Python/TypeScript parity fixture."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "web" / "src" / "lib" / "fixtures" / "parity.json",
    )
    args = parser.parse_args(argv)
    target = write_parity_fixture(args.output)
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

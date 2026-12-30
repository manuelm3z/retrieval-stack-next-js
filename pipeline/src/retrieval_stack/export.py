from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .bm25 import DEFAULT_B, DEFAULT_K1, BM25Index
from .chunkers import (
    DEFAULT_CHUNK_SIZE_TOKENS,
    DEFAULT_OVERLAP_TOKENS,
    chunk_corpus,
)
from .corpus import CorpusError, read_corpus_revision
from .dense import DenseIndex
from .embeddings import (
    BROWSER_MODEL_DTYPE,
    BROWSER_MODEL_ID,
    BROWSER_MODEL_REVISION,
    MODEL_ID,
    MODEL_REVISION,
    QUERY_PREFIX,
    Encoder,
)
from .evaluate import (
    DEFAULT_RERANK_CANDIDATES,
    DEFAULT_SOURCE_TOP_K,
    DEFAULT_TOP_K,
    VARIANT_NAMES,
)
from .fusion import DEFAULT_RRF_K
from .rerank import (
    MAX_SEQUENCE_LENGTH,
    RERANKER_BROWSER_DTYPE,
    RERANKER_BROWSER_FILE,
    RERANKER_MODEL_ID,
    RERANKER_MODEL_REVISION,
)

SCHEMA_VERSION = 1
ARTIFACT_SCHEMA = "retrieval-stack-artifacts"
MANIFEST_NAME = "manifest.json"
REQUIRED_FILES = (
    "bm25.json",
    "chunks.json",
    "dense.json",
    "metrics.json",
    "models.json",
)
_MANIFEST_FIELDS = (
    "schema_version",
    "artifact_schema",
    "corpus",
    "chunker",
    "chunker_config",
    "bm25",
    "dense",
    "rrf",
    "reranker",
    "evaluation",
    "files",
)

Manifest = dict[str, Any]


class ArtifactError(ValueError):
    """Raised when an exported artifact set is missing or inconsistent."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dump_pretty(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _dump_compact(payload: Any) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _write_file(
    output_dir: Path,
    name: str,
    data: bytes,
    files: list[dict[str, Any]],
) -> None:
    target = output_dir / name
    target.write_bytes(data)
    files.append(
        {
            "path": name,
            "bytes": len(data),
            "sha256": _sha256_bytes(data),
        }
    )


def encode_vectors(vectors: np.ndarray) -> str:
    array = np.ascontiguousarray(vectors, dtype="<f4")
    return base64.b64encode(array.tobytes()).decode("ascii")


def decode_vectors(encoded: object, count: object, dimensions: object) -> np.ndarray:
    if not isinstance(encoded, str):
        raise ArtifactError("dense artifact field 'vectors': must be a base64 string")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ArtifactError("dense artifact field 'count': must be a non-negative integer")
    if (
        isinstance(dimensions, bool)
        or not isinstance(dimensions, int)
        or dimensions <= 0
    ):
        raise ArtifactError("dense artifact field 'dimensions': must be positive")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ArtifactError(f"dense artifact field 'vectors': invalid base64: {exc}") from exc
    expected = count * dimensions * 4
    if len(raw) != expected:
        raise ArtifactError(
            "dense artifact field 'vectors': expected "
            f"{expected} bytes for {count} x {dimensions} float32 values, got {len(raw)}"
        )
    return np.frombuffer(raw, dtype="<f4").reshape(count, dimensions).copy()


def _read_metrics(metrics_path: Path) -> dict[str, Any]:
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"metrics file {metrics_path}: {exc}") from exc
    if not isinstance(metrics, dict):
        raise ArtifactError(f"metrics file {metrics_path}: must contain a JSON object")
    if metrics.get("schema_version") != SCHEMA_VERSION:
        raise ArtifactError(
            f"metrics file {metrics_path}: schema_version must be {SCHEMA_VERSION}"
        )
    if "pipeline" not in metrics:
        raise ArtifactError(f"metrics file {metrics_path}: missing 'pipeline'")
    return metrics


def _corpus_revision(corpus_root: Path) -> str | None:
    revision_file = corpus_root.parent / "corpus-revision.txt"
    if not revision_file.is_file():
        return None
    try:
        return read_corpus_revision(revision_file)
    except CorpusError:
        return None


def export_artifacts(
    output_dir: str | Path,
    *,
    corpus_root: str | Path | None = None,
    cache_dir: str | Path | None = None,
    metrics_path: str | Path | None = None,
    chunker: str = "fixed",
    chunk_size_tokens: int | None = None,
    overlap_tokens: int | None = None,
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
    encoder: Encoder | None = None,
) -> Manifest:
    """Export the static browser artifacts and their integrity manifest."""
    repo_root = Path(__file__).resolve().parents[3]
    output = Path(output_dir)
    corpus = Path(corpus_root) if corpus_root is not None else repo_root / "data" / "corpus"
    cache = (
        Path(cache_dir)
        if cache_dir is not None
        else repo_root / "pipeline" / ".cache" / "embeddings"
    )
    metrics_source = (
        Path(metrics_path)
        if metrics_path is not None
        else repo_root / "data" / "evaluation" / "metrics.json"
    )

    metrics = _read_metrics(metrics_source)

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

    chunks = chunk_corpus(corpus, chunker=chunker, **chunker_config)
    bm25_index = BM25Index.build(chunks, k1=k1, b=b)
    dense_index = DenseIndex.build(chunks, cache_dir=cache, encoder=encoder)

    bm25_payload = bm25_index.to_dict()
    bm25_payload["chunks"] = [
        {
            "chunk_id": chunk.chunk_id,
            "page_path": chunk.page_path,
        }
        for chunk in chunks
    ]

    chunks_payload = {
        "schema_version": SCHEMA_VERSION,
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "page_path": chunk.page_path,
                "heading_path": list(chunk.heading_path),
                "text": chunk.text,
            }
            for chunk in chunks
        ],
    }

    rrf_config = metrics.get("rrf") if isinstance(metrics.get("rrf"), Mapping) else {}
    reranker_metrics = (
        metrics.get("reranker")
        if isinstance(metrics.get("reranker"), Mapping)
        else {}
    )
    evaluation_metrics = (
        metrics.get("evaluation")
        if isinstance(metrics.get("evaluation"), Mapping)
        else {}
    )

    dense_payload = {
        "schema_version": SCHEMA_VERSION,
        "model_id": dense_index.model_id,
        "revision": dense_index.revision,
        "dimensions": dense_index.dimensions,
        "browser_model_id": BROWSER_MODEL_ID,
        "browser_model_revision": BROWSER_MODEL_REVISION,
        "browser_dtype": BROWSER_MODEL_DTYPE,
        "query_prefix": QUERY_PREFIX,
        "dtype": "float32",
        "encoding": "base64-le",
        "count": int(dense_index.vectors.shape[0]),
        "vectors": encode_vectors(dense_index.vectors),
    }

    models_payload = {
        "schema_version": SCHEMA_VERSION,
        "dense": {
            "model_id": BROWSER_MODEL_ID,
            "revision": BROWSER_MODEL_REVISION,
            "dtype": BROWSER_MODEL_DTYPE,
            "query_prefix": QUERY_PREFIX,
        },
        "reranker": {
            "model_id": RERANKER_MODEL_ID,
            "revision": RERANKER_MODEL_REVISION,
            "dtype": RERANKER_BROWSER_DTYPE,
            "onnx_file": RERANKER_BROWSER_FILE,
            "max_sequence_length": MAX_SEQUENCE_LENGTH,
            "candidates": int(
                reranker_metrics.get("candidates", DEFAULT_RERANK_CANDIDATES)
            ),
            "top_n": int(reranker_metrics.get("top_n", DEFAULT_TOP_K)),
        },
        "evaluation": {
            "scope": metrics.get("latency_protocol", {}).get(
                "scope", "python_offline_cpu"
            )
            if isinstance(metrics.get("latency_protocol"), Mapping)
            else "python_offline_cpu",
            "model_load_ms": (
                metrics.get("latency_protocol", {}).get("model_load_ms", {})
                if isinstance(metrics.get("latency_protocol"), Mapping)
                else {}
            ),
        },
    }

    output.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []
    _write_file(output, "bm25.json", _dump_compact(bm25_payload), files)
    _write_file(output, "chunks.json", _dump_compact(chunks_payload), files)
    _write_file(output, "dense.json", _dump_compact(dense_payload), files)
    _write_file(output, "metrics.json", metrics_source.read_bytes(), files)
    _write_file(output, "models.json", _dump_pretty(models_payload), files)
    files.sort(key=lambda entry: entry["path"])

    manifest: Manifest = {
        "schema_version": SCHEMA_VERSION,
        "artifact_schema": ARTIFACT_SCHEMA,
        "corpus": {
            "revision": _corpus_revision(corpus),
            "chunks": len(chunks),
            "pages": len({chunk.page_path for chunk in chunks}),
        },
        "chunker": chunker,
        "chunker_config": chunker_config,
        "bm25": {
            "k1": bm25_index.k1,
            "b": bm25_index.b,
            "tokenizer": bm25_index.tokenizer,
        },
        "dense": {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "dimensions": dense_index.dimensions,
            "browser_model_id": BROWSER_MODEL_ID,
            "browser_model_revision": BROWSER_MODEL_REVISION,
            "browser_dtype": BROWSER_MODEL_DTYPE,
            "vectors_file": "dense.json",
        },
        "rrf": {
            "k": float(rrf_config.get("k", DEFAULT_RRF_K)),
            "source_top_k": int(
                rrf_config.get("source_top_k", DEFAULT_SOURCE_TOP_K)
            ),
        },
        "reranker": {
            "model_id": RERANKER_MODEL_ID,
            "revision": RERANKER_MODEL_REVISION,
            "browser_dtype": RERANKER_BROWSER_DTYPE,
            "max_sequence_length": MAX_SEQUENCE_LENGTH,
            "candidates": int(
                reranker_metrics.get("candidates", DEFAULT_RERANK_CANDIDATES)
            ),
            "top_n": int(reranker_metrics.get("top_n", DEFAULT_TOP_K)),
        },
        "evaluation": {
            "variants": list(
                evaluation_metrics.get("variants", list(VARIANT_NAMES))
            ),
            "top_k": int(evaluation_metrics.get("top_k", DEFAULT_TOP_K)),
            "recall_k_values": list(
                evaluation_metrics.get("recall_k_values", [1, 5, 10])
            ),
            "metrics_file": "metrics.json",
        },
        "files": files,
    }
    (output / MANIFEST_NAME).write_bytes(_dump_pretty(manifest))
    return manifest


def validate_manifest(record: object) -> Manifest:
    if not isinstance(record, dict):
        raise ArtifactError(
            f"manifest must be a JSON object, got {type(record).__name__}"
        )
    for field in _MANIFEST_FIELDS:
        if field not in record:
            raise ArtifactError(f"manifest field {field!r}: missing")
    schema_version = record["schema_version"]
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != SCHEMA_VERSION
    ):
        raise ArtifactError(
            f"manifest field 'schema_version': expected {SCHEMA_VERSION}, "
            f"got {schema_version!r}"
        )
    if record["artifact_schema"] != ARTIFACT_SCHEMA:
        raise ArtifactError(
            f"manifest field 'artifact_schema': expected {ARTIFACT_SCHEMA!r}, "
            f"got {record['artifact_schema']!r}"
        )

    files = record["files"]
    if not isinstance(files, list):
        raise ArtifactError("manifest field 'files': must be a list")
    seen: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict):
            raise ArtifactError("manifest files entries must be objects")
        for field in ("path", "bytes", "sha256"):
            if field not in entry:
                raise ArtifactError(
                    f"manifest file entry field {field!r}: missing"
                )
        name = entry["path"]
        if not isinstance(name, str) or not name or "/" in name or "\\" in name:
            raise ArtifactError(
                f"manifest file entry path must be a plain file name, got {name!r}"
            )
        if name in seen:
            raise ArtifactError(f"manifest file entry {name!r}: duplicate")
        seen.add(name)
        size = entry["bytes"]
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ArtifactError(
                f"manifest file entry {name!r}: bytes must be a non-negative integer"
            )
        digest = entry["sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ArtifactError(
                f"manifest file entry {name!r}: sha256 must be 64 lowercase hex characters"
            )
    missing = [name for name in REQUIRED_FILES if name not in seen]
    if missing:
        raise ArtifactError(f"manifest files: missing required files {missing}")
    return record


def load_manifest(output_dir: str | Path) -> Manifest:
    root = Path(output_dir)
    manifest_path = root / MANIFEST_NAME
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"manifest {manifest_path}: {exc}") from exc
    manifest = validate_manifest(raw)

    for entry in manifest["files"]:
        name = entry["path"]
        path = root / name
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise ArtifactError(f"artifact file {name!r}: {exc}") from exc
        if len(data) != entry["bytes"]:
            raise ArtifactError(
                f"artifact file {name!r}: expected {entry['bytes']} bytes, "
                f"got {len(data)}"
            )
        actual = _sha256_bytes(data)
        if actual != entry["sha256"]:
            raise ArtifactError(f"artifact file {name!r}: sha256 mismatch")
    return manifest


def load_artifacts(output_dir: str | Path) -> dict[str, Any]:
    root = Path(output_dir)
    manifest = load_manifest(root)
    loaded: dict[str, Any] = {"manifest": manifest}
    for name, key in (
        ("bm25.json", "bm25"),
        ("chunks.json", "chunks"),
        ("dense.json", "dense"),
        ("metrics.json", "metrics"),
        ("models.json", "models"),
    ):
        try:
            payload = json.loads((root / name).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"artifact file {name!r}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ArtifactError(f"artifact file {name!r}: must contain an object")
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ArtifactError(
                f"artifact file {name!r}: schema_version must be {SCHEMA_VERSION}"
            )
        loaded[key] = payload

    dense = loaded["dense"]
    vectors = decode_vectors(
        dense.get("vectors"),
        dense.get("count"),
        dense.get("dimensions"),
    )
    chunk_count = len(loaded["chunks"].get("chunks", []))
    if vectors.shape[0] != chunk_count:
        raise ArtifactError(
            "dense artifact vectors do not match chunk count: "
            f"{vectors.shape[0]} vectors for {chunk_count} chunks"
        )
    loaded["dense_vectors"] = vectors
    return loaded


def main(argv: Sequence[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="Export static retrieval artifacts for the browser demo."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "web" / "public" / "artifacts",
    )
    parser.add_argument(
        "--corpus", type=Path, default=repo_root / "data" / "corpus"
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=repo_root / "pipeline" / ".cache" / "embeddings",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=repo_root / "data" / "evaluation" / "metrics.json",
    )
    parser.add_argument("--chunker", choices=("fixed", "header"), default="fixed")
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--overlap", type=int, default=None)
    parser.add_argument("--k1", type=float, default=DEFAULT_K1)
    parser.add_argument("--b", type=float, default=DEFAULT_B)
    args = parser.parse_args(argv)

    manifest = export_artifacts(
        args.output,
        corpus_root=args.corpus,
        cache_dir=args.cache_dir,
        metrics_path=args.metrics,
        chunker=args.chunker,
        chunk_size_tokens=args.chunk_size,
        overlap_tokens=args.overlap,
        k1=args.k1,
        b=args.b,
    )
    total_bytes = sum(entry["bytes"] for entry in manifest["files"])
    summary = {
        "output": str(args.output),
        "files": manifest["files"],
        "total_bytes": total_bytes,
        "corpus": manifest["corpus"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

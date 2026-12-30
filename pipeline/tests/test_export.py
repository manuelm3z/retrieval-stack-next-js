from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import pytest

from retrieval_stack.chunks import Chunk
from retrieval_stack.export import (
    ArtifactError,
    decode_vectors,
    encode_vectors,
    export_artifacts,
    load_artifacts,
    load_manifest,
)


class FakeEncoder:
    def encode(self, sentences, **kwargs):
        rows = []
        for text in sentences:
            rng = np.random.default_rng(zlib.crc32(text.encode("utf-8")))
            rows.append(rng.normal(size=4))
        return np.asarray(rows, dtype=np.float32)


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


def _write_metrics(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "pipeline": "python_offline_cpu",
                "rrf": {"k": 60.0, "source_top_k": 20},
                "reranker": {"candidates": 20, "top_n": 10},
                "evaluation": {
                    "variants": ["bm25", "dense", "rrf", "rrf_rerank"],
                    "top_k": 10,
                    "recall_k_values": [1, 5, 10],
                },
            }
        ),
        encoding="utf-8",
    )


def _export(tmp_path: Path) -> Path:
    corpus_root = tmp_path / "corpus"
    _write_corpus(corpus_root)
    metrics_path = tmp_path / "metrics.json"
    _write_metrics(metrics_path)
    output_dir = tmp_path / "artifacts"
    export_artifacts(
        output_dir,
        corpus_root=corpus_root,
        cache_dir=tmp_path / "cache",
        metrics_path=metrics_path,
        encoder=FakeEncoder(),
    )
    return output_dir


def test_export_round_trip_and_required_metadata(tmp_path: Path) -> None:
    output_dir = _export(tmp_path)

    manifest = load_manifest(output_dir)
    assert manifest["schema_version"] == 1
    assert manifest["artifact_schema"] == "retrieval-stack-artifacts"
    assert manifest["corpus"] == {"revision": None, "chunks": 2, "pages": 2}
    assert manifest["chunker"] == "fixed"
    assert manifest["chunker_config"] == {
        "chunk_size_tokens": 160,
        "overlap_tokens": 32,
    }
    assert manifest["bm25"]["tokenizer"] == "nfkc-lower-alnum"
    assert manifest["dense"]["dimensions"] == 4
    assert manifest["rrf"] == {"k": 60.0, "source_top_k": 20}
    assert [entry["path"] for entry in manifest["files"]] == [
        "bm25.json",
        "chunks.json",
        "dense.json",
        "metrics.json",
        "models.json",
    ]
    for entry in manifest["files"]:
        data = (output_dir / entry["path"]).read_bytes()
        assert entry["bytes"] == len(data)
        assert len(entry["sha256"]) == 64

    loaded = load_artifacts(output_dir)
    assert len(loaded["chunks"]["chunks"]) == 2
    assert loaded["dense"]["count"] == 2
    assert loaded["dense_vectors"].shape == (2, 4)
    assert loaded["metrics"]["pipeline"] == "python_offline_cpu"
    assert loaded["models"]["dense"]["model_id"] == "Xenova/multilingual-e5-small"
    assert loaded["bm25"]["doc_count"] == 2
    assert (
        loaded["chunks"]["chunks"][0]["chunk_id"]
        == "docs/alpha.mdx::fixed::0000"
    )


def test_export_is_deterministic(tmp_path: Path) -> None:
    first = _export(tmp_path / "one")
    second = _export(tmp_path / "two")
    for entry in load_manifest(first)["files"]:
        name = entry["path"]
        assert (first / name).read_bytes() == (second / name).read_bytes()
    assert (first / "manifest.json").read_bytes() == (
        second / "manifest.json"
    ).read_bytes()


def test_load_rejects_hash_mismatch(tmp_path: Path) -> None:
    output_dir = _export(tmp_path)
    chunks_path = output_dir / "chunks.json"
    original = chunks_path.read_bytes()
    assert b"Alpha" in original
    chunks_path.write_bytes(original.replace(b"Alpha", b"Alphb", 1))

    with pytest.raises(ArtifactError, match="sha256 mismatch"):
        load_manifest(output_dir)
    with pytest.raises(ArtifactError, match="sha256 mismatch"):
        load_artifacts(output_dir)


def test_load_rejects_schema_version_mismatch(tmp_path: Path) -> None:
    output_dir = _export(tmp_path)
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 2
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ArtifactError, match="schema_version"):
        load_manifest(output_dir)


def test_load_rejects_missing_metadata(tmp_path: Path) -> None:
    output_dir = _export(tmp_path)
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["reranker"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ArtifactError, match="reranker"):
        load_manifest(output_dir)


def test_load_rejects_tampered_dense_vectors(tmp_path: Path) -> None:
    output_dir = _export(tmp_path)
    dense_path = output_dir / "dense.json"
    dense = json.loads(dense_path.read_text(encoding="utf-8"))
    dense["vectors"] = "AAAA"
    dense_path.write_text(json.dumps(dense), encoding="utf-8")

    with pytest.raises(ArtifactError):
        load_artifacts(output_dir)


def test_vector_encoding_round_trip() -> None:
    vectors = np.asarray([[0.5, -1.25, 2.0]], dtype=np.float32)
    encoded = encode_vectors(vectors)
    decoded = decode_vectors(encoded, 1, 3)
    assert decoded.dtype == np.float32
    assert decoded.tolist() == vectors.tolist()

    with pytest.raises(ArtifactError):
        decode_vectors("not base64!", 1, 3)
    with pytest.raises(ArtifactError):
        decode_vectors(encoded, 2, 3)


def test_chunk_record_requires_valid_text() -> None:
    chunk = Chunk(
        chunk_id="docs/a.mdx::fixed::0000",
        page_path="docs/a.mdx",
        heading_path=("A",),
        text="alpha",
        start_offset=0,
        end_offset=5,
        chunker="fixed",
        config={},
    )
    assert chunk.text == "alpha"

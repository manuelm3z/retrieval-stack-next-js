from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from retrieval_stack import embeddings
from retrieval_stack.embeddings import (
    CACHE_SCHEMA_VERSION,
    MODEL_ID,
    MODEL_REVISION,
    EmbeddingCacheError,
    EmbeddingError,
    embed_texts,
    embedding_cache_key,
    normalize_text,
)


def _fake_raw_vectors(sentences: list[str]) -> np.ndarray:
    rows = []
    for text in sentences:
        shape = sum(ord(char) for char in text)
        rows.append(
            [
                1.0 + len(text) % 3,
                float(shape % 11) + 0.5,
                float(shape % 7) + 1.0,
                0.25,
            ]
        )
    return np.asarray(rows, dtype=np.float32)


class FakeEncoder:
    def __init__(self, fn=None) -> None:
        self.calls: list[dict[str, object]] = []
        self._fn = fn or _fake_raw_vectors

    def encode(self, sentences, **kwargs) -> np.ndarray:
        texts = list(sentences)
        self.calls.append({"sentences": texts, **kwargs})
        return self._fn(texts)


def test_embed_texts_caches_miss_then_hit_with_normalized_prefixed_input(
    tmp_path: Path,
) -> None:
    encoder = FakeEncoder()

    first = embed_texts(
        ["  ¿Cómo   funciona la caché?\n"],
        MODEL_ID,
        MODEL_REVISION,
        tmp_path,
        prefix="query: ",
        encoder=encoder,
    )
    second = embed_texts(
        ["¿Cómo funciona la caché?"],
        MODEL_ID,
        MODEL_REVISION,
        tmp_path,
        prefix="query: ",
        encoder=encoder,
    )

    assert len(encoder.calls) == 1
    call = encoder.calls[0]
    assert call["sentences"] == ["query: ¿Cómo funciona la caché?"]
    assert call["normalize_embeddings"] is True
    assert call["convert_to_numpy"] is True
    assert call["show_progress_bar"] is False
    assert first.shape == (1, 4)
    assert first.dtype == np.float32
    assert np.allclose(np.linalg.norm(first[0]), 1.0, atol=1e-6)
    assert np.array_equal(second, first)
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert len(list(tmp_path.glob("*.npy"))) == 1

    metadata = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert metadata["schema_version"] == CACHE_SCHEMA_VERSION
    assert metadata["model_id"] == MODEL_ID
    assert metadata["revision"] == MODEL_REVISION
    assert metadata["prefix"] == "query: "
    assert metadata["normalization"] == "nfkc-collapse-ws"
    assert metadata["dimensions"] == 4
    assert metadata["dtype"] == "float32"


def test_cache_key_changes_for_model_revision_prefix_and_text(tmp_path: Path) -> None:
    base = embedding_cache_key(
        "¿Cómo funciona la caché?", model_id="m", revision="r1", prefix="query: "
    )
    assert base == embedding_cache_key(
        "  ¿Cómo   funciona la caché? ",
        model_id="m",
        revision="r1",
        prefix="query: ",
    )
    assert base != embedding_cache_key(
        "¿Cómo funciona la caché?", model_id="m", revision="r2", prefix="query: "
    )
    assert base != embedding_cache_key(
        "¿Cómo funciona la caché?", model_id="other", revision="r1", prefix="query: "
    )
    assert base != embedding_cache_key(
        "¿Cómo funciona la caché?", model_id="m", revision="r1", prefix="passage: "
    )
    assert base != embedding_cache_key(
        "¿Cómo funciona la caché de datos?",
        model_id="m",
        revision="r1",
        prefix="query: ",
    )

    encoder = FakeEncoder()
    first = embed_texts(
        ["caché"], "m", "r1", tmp_path, prefix="query: ", encoder=encoder
    )
    changed_revision = embed_texts(
        ["caché"], "m", "r2", tmp_path, prefix="query: ", encoder=encoder
    )
    changed_prefix = embed_texts(
        ["caché"], "m", "r1", tmp_path, prefix="passage: ", encoder=encoder
    )

    assert len(encoder.calls) == 3
    assert len(list(tmp_path.glob("*.json"))) == 3
    assert np.array_equal(first, changed_revision)
    assert np.array_equal(first.shape, changed_prefix.shape)


def test_repeated_texts_in_one_call_are_encoded_once(
    tmp_path: Path,
) -> None:
    encoder = FakeEncoder()

    vectors = embed_texts(
        ["uno", "dos", "  uno  "],
        MODEL_ID,
        MODEL_REVISION,
        tmp_path,
        encoder=encoder,
    )

    assert encoder.calls[0]["sentences"] == ["uno", "dos"]
    assert vectors.shape == (3, 4)
    assert np.array_equal(vectors[0], vectors[2])
    assert not np.array_equal(vectors[0], vectors[1])


def test_zero_vectors_are_cached_without_nan(tmp_path: Path) -> None:
    def raw(sentences: list[str]) -> np.ndarray:
        return np.asarray(
            [[0.0, 0.0, 0.0, 0.0] if text == "zero" else [1.0, 2.0, 3.0, 4.0]
             for text in sentences],
            dtype=np.float32,
        )

    encoder = FakeEncoder(raw)
    first = embed_texts(
        ["zero", "uno"], MODEL_ID, MODEL_REVISION, tmp_path, encoder=encoder
    )
    second = embed_texts(
        ["zero", "uno"], MODEL_ID, MODEL_REVISION, tmp_path, encoder=encoder
    )

    assert len(encoder.calls) == 1
    assert np.all(first[0] == 0.0)
    assert np.all(np.isfinite(first))
    assert np.allclose(np.linalg.norm(first[1]), 1.0, atol=1e-6)
    assert np.array_equal(second, first)


def test_stale_or_corrupt_cache_entries_raise_instead_of_being_reused(
    tmp_path: Path,
) -> None:
    encoder = FakeEncoder()
    embed_texts(["hola"], "m", "r1", tmp_path, prefix="query: ", encoder=encoder)
    metadata_path = next(tmp_path.glob("*.json"))
    vector_path = next(tmp_path.glob("*.npy"))

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["revision"] = "old-revision"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(EmbeddingCacheError, match="does not match"):
        embed_texts(
            ["hola"], "m", "r1", tmp_path, prefix="query: ", encoder=encoder
        )
    assert len(encoder.calls) == 1

    metadata["revision"] = "r1"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    tampered = np.load(vector_path, allow_pickle=False).copy()
    tampered[0] += 0.5
    with vector_path.open("wb") as handle:
        np.save(handle, tampered, allow_pickle=False)
    with pytest.raises(EmbeddingCacheError, match="hash"):
        embed_texts(
            ["hola"], "m", "r1", tmp_path, prefix="query: ", encoder=encoder
        )

    vector_path.unlink()
    with pytest.raises(EmbeddingCacheError, match="incomplete"):
        embed_texts(
            ["hola"], "m", "r1", tmp_path, prefix="query: ", encoder=encoder
        )


def test_corrupt_cache_metadata_is_reported(tmp_path: Path) -> None:
    encoder = FakeEncoder()
    embed_texts(["hola"], "m", "r1", tmp_path, encoder=encoder)
    metadata_path = next(tmp_path.glob("*.json"))
    metadata_path.write_text("{not json", encoding="utf-8")

    with pytest.raises(EmbeddingCacheError, match="unreadable metadata"):
        embed_texts(["hola"], "m", "r1", tmp_path, encoder=encoder)


def test_encoder_output_validation_and_empty_inputs(tmp_path: Path) -> None:
    empty = embed_texts([], MODEL_ID, MODEL_REVISION, tmp_path)
    assert empty.shape == (0, 0)

    with pytest.raises(TypeError, match="sequence of strings"):
        embed_texts("not a list", MODEL_ID, MODEL_REVISION, tmp_path)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"texts\[0\]"):
        embed_texts([123], MODEL_ID, MODEL_REVISION, tmp_path)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="revision"):
        embed_texts(["hola"], MODEL_ID, "", tmp_path)
    with pytest.raises(ValueError, match="batch_size"):
        embed_texts(["hola"], MODEL_ID, MODEL_REVISION, tmp_path, batch_size=0)

    wrong_rows = FakeEncoder(lambda sentences: np.ones((3, 4), dtype=np.float32))
    with pytest.raises(EmbeddingError, match="rows"):
        embed_texts(["hola"], MODEL_ID, MODEL_REVISION, tmp_path, encoder=wrong_rows)

    wrong_shape = FakeEncoder(lambda sentences: np.ones((1, 4, 1), dtype=np.float32))
    with pytest.raises(EmbeddingError, match="2D"):
        embed_texts(["hola"], MODEL_ID, MODEL_REVISION, tmp_path, encoder=wrong_shape)

    non_finite = FakeEncoder(
        lambda sentences: np.asarray([[1.0, float("nan"), 0.0, 0.0]], dtype=np.float32)
    )
    with pytest.raises(EmbeddingError, match="non-finite"):
        embed_texts(["hola"], MODEL_ID, MODEL_REVISION, tmp_path, encoder=non_finite)


def test_default_encoder_loader_receives_pinned_model_and_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str]] = []
    fake = FakeEncoder()

    def loader(model_id: str, revision: str) -> FakeEncoder:
        calls.append((model_id, revision))
        return fake

    monkeypatch.setattr(embeddings, "_load_model", loader)

    embed_texts(["hola"], MODEL_ID, MODEL_REVISION, tmp_path)

    assert calls == [(MODEL_ID, MODEL_REVISION)]
    assert len(fake.calls) == 1


def test_normalize_text_is_nfkc_and_collapses_whitespace() -> None:
    assert normalize_text("  Cafe\u0301\t funciona\n\nbien  ") == "Café funciona bien"
    assert normalize_text("ＡＢＣ　１２３") == "ABC 123"

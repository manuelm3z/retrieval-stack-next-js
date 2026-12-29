from __future__ import annotations

import hashlib
import json
import math
import os
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL_DIMENSIONS = 384
MODEL_LICENSE = "MIT"
MODEL_MAX_SEQ_LENGTH = 512

BROWSER_MODEL_ID = "Xenova/multilingual-e5-small"
BROWSER_MODEL_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
BROWSER_MODEL_DTYPE = "q8"

QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "
NORMALIZATION_ID = "nfkc-collapse-ws"

CACHE_SCHEMA_VERSION = 1
DEFAULT_BATCH_SIZE = 32


class EmbeddingError(ValueError):
    """Raised when embedding inputs or model outputs are invalid."""


class EmbeddingCacheError(EmbeddingError):
    """Raised when a cached embedding entry is incomplete or stale."""


class Encoder(Protocol):
    def encode(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray: ...


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def embedding_cache_key(
    text: str,
    *,
    model_id: str = MODEL_ID,
    revision: str = MODEL_REVISION,
    prefix: str = "",
) -> str:
    normalized = normalize_text(text)
    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "model_id": model_id,
        "revision": revision,
        "prefix": prefix,
        "normalization": NORMALIZATION_ID,
        "normalized_embeddings": True,
        "text": normalized,
    }
    encoded = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return _sha256(encoded)


def l2_normalize_rows(vectors: np.ndarray) -> np.ndarray:
    array = np.asarray(vectors, dtype=np.float64)
    if array.ndim not in (1, 2):
        raise EmbeddingError(
            f"vectors must be 1D or 2D, got shape {array.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise EmbeddingError("vectors must contain only finite values")
    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    normalized = np.divide(
        array,
        norms,
        out=np.zeros_like(array),
        where=norms > 0,
    )
    return normalized.astype(np.float32)


def _validate_identifier(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _validate_prefix(prefix: object) -> str:
    if not isinstance(prefix, str):
        raise TypeError(f"prefix must be a string, got {type(prefix).__name__}")
    return prefix


def _validate_batch_size(batch_size: object) -> int:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError(
            f"batch_size must be an integer, got {type(batch_size).__name__}"
        )
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    return batch_size


def _cache_paths(cache_dir: Path, key: str) -> tuple[Path, Path]:
    return cache_dir / f"{key}.json", cache_dir / f"{key}.npy"


def _vector_sha256(vector: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(vector).tobytes()).hexdigest()


def _metadata(
    *,
    key: str,
    model_id: str,
    revision: str,
    prefix: str,
    normalized_text: str,
    dimensions: int,
    vector_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "cache_key": key,
        "model_id": model_id,
        "revision": revision,
        "prefix": prefix,
        "normalization": NORMALIZATION_ID,
        "normalized_embeddings": True,
        "text_sha256": _sha256(normalized_text),
        "dimensions": dimensions,
        "dtype": "float32",
        "vector_sha256": vector_sha256,
    }


def _read_cached_vector(
    cache_dir: Path,
    *,
    key: str,
    model_id: str,
    revision: str,
    prefix: str,
    normalized_text: str,
) -> np.ndarray | None:
    metadata_path, vector_path = _cache_paths(cache_dir, key)
    metadata_exists = metadata_path.exists()
    vector_exists = vector_path.exists()
    if not metadata_exists and not vector_exists:
        return None
    if not metadata_exists or not vector_exists:
        raise EmbeddingCacheError(
            f"embedding cache entry {key} is incomplete: "
            "metadata and vector files must both exist"
        )

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EmbeddingCacheError(
            f"embedding cache entry {key} has unreadable metadata: {exc}"
        ) from exc
    if not isinstance(metadata, dict):
        raise EmbeddingCacheError(
            f"embedding cache entry {key} metadata must be an object"
        )

    expected_fields: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "cache_key": key,
        "model_id": model_id,
        "revision": revision,
        "prefix": prefix,
        "normalization": NORMALIZATION_ID,
        "normalized_embeddings": True,
        "text_sha256": _sha256(normalized_text),
    }
    for field, value in expected_fields.items():
        if field not in metadata:
            raise EmbeddingCacheError(
                f"embedding cache entry {key} metadata field {field!r}: missing"
            )
        if metadata[field] != value:
            raise EmbeddingCacheError(
                f"embedding cache entry {key} metadata does not match "
                "the requested model, revision, prefix or text"
            )
    allowed_fields = set(expected_fields) | {
        "dimensions",
        "dtype",
        "vector_sha256",
    }
    missing_fields = sorted(allowed_fields - set(metadata))
    if missing_fields:
        raise EmbeddingCacheError(
            f"embedding cache entry {key} metadata fields missing: {missing_fields}"
        )
    extra_fields = sorted(set(metadata) - allowed_fields)
    if extra_fields:
        raise EmbeddingCacheError(
            f"embedding cache entry {key} has unexpected metadata fields: "
            f"{extra_fields}"
        )
    if metadata["dtype"] != "float32":
        raise EmbeddingCacheError(
            f"embedding cache entry {key} metadata dtype must be float32"
        )

    dimensions = metadata.get("dimensions")
    if (
        isinstance(dimensions, bool)
        or not isinstance(dimensions, int)
        or dimensions <= 0
    ):
        raise EmbeddingCacheError(
            f"embedding cache entry {key} has invalid dimensions: {dimensions!r}"
        )

    try:
        vector = np.load(vector_path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise EmbeddingCacheError(
            f"embedding cache entry {key} has unreadable vector: {exc}"
        ) from exc

    if not isinstance(vector, np.ndarray):
        raise EmbeddingCacheError(
            f"embedding cache entry {key} vector must be a NumPy array"
        )
    if vector.dtype != np.float32:
        raise EmbeddingCacheError(
            f"embedding cache entry {key} vector dtype must be float32, "
            f"got {vector.dtype}"
        )
    if vector.shape != (dimensions,):
        raise EmbeddingCacheError(
            f"embedding cache entry {key} vector shape {vector.shape} "
            f"does not match metadata dimensions {dimensions}"
        )
    if not np.all(np.isfinite(vector)):
        raise EmbeddingCacheError(
            f"embedding cache entry {key} vector contains non-finite values"
        )
    if metadata["vector_sha256"] != _vector_sha256(vector):
        raise EmbeddingCacheError(
            f"embedding cache entry {key} vector does not match metadata hash"
        )
    norm = float(np.linalg.norm(vector.astype(np.float64)))
    if norm != 0.0 and not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-4):
        raise EmbeddingCacheError(
            f"embedding cache entry {key} vector is not unit length "
            f"(norm={norm})"
        )
    return vector


def _write_cached_vector(
    cache_dir: Path,
    *,
    key: str,
    model_id: str,
    revision: str,
    prefix: str,
    normalized_text: str,
    vector: np.ndarray,
) -> None:
    metadata_path, vector_path = _cache_paths(cache_dir, key)
    cache_dir.mkdir(parents=True, exist_ok=True)

    vector_tmp = cache_dir / f".{key}.npy.tmp"
    metadata_tmp = cache_dir / f".{key}.json.tmp"
    try:
        with vector_tmp.open("wb") as handle:
            np.save(handle, vector, allow_pickle=False)
        os.replace(vector_tmp, vector_path)

        metadata = _metadata(
            key=key,
            model_id=model_id,
            revision=revision,
            prefix=prefix,
            normalized_text=normalized_text,
            dimensions=int(vector.shape[0]),
            vector_sha256=_vector_sha256(vector),
        )
        metadata_tmp.write_text(
            json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
        os.replace(metadata_tmp, metadata_path)
    finally:
        vector_tmp.unlink(missing_ok=True)
        metadata_tmp.unlink(missing_ok=True)


def _load_model(model_id: str, revision: str) -> Encoder:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_id, revision=revision)


def _normalize_encoded_rows(raw: object, expected_rows: int) -> np.ndarray:
    try:
        array = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise EmbeddingError(f"encoder returned non-numeric output: {exc}") from exc
    if array.ndim != 2:
        raise EmbeddingError(
            f"encoder must return a 2D array, got shape {array.shape}"
        )
    if array.shape[0] != expected_rows:
        raise EmbeddingError(
            f"encoder returned {array.shape[0]} rows for {expected_rows} texts"
        )
    if array.shape[1] <= 0:
        raise EmbeddingError("encoder returned zero-dimensional embeddings")
    if not np.all(np.isfinite(array)):
        raise EmbeddingError("encoder returned non-finite embedding values")
    return l2_normalize_rows(array)


def embed_texts(
    texts: Sequence[str],
    model_id: str,
    revision: str,
    cache_dir: str | Path,
    *,
    prefix: str = "",
    batch_size: int = DEFAULT_BATCH_SIZE,
    cache: bool = True,
    encoder: Encoder | None = None,
) -> np.ndarray:
    _validate_identifier("model_id", model_id)
    _validate_identifier("revision", revision)
    _validate_prefix(prefix)
    _validate_batch_size(batch_size)
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
        raise TypeError(
            "texts must be a sequence of strings, got "
            f"{type(texts).__name__}"
        )
    normalized_texts: list[str] = []
    for index, text in enumerate(texts):
        if not isinstance(text, str):
            raise TypeError(
                f"texts[{index}] must be a string, got {type(text).__name__}"
            )
        normalized_texts.append(normalize_text(text))

    cache_root = Path(cache_dir)
    if not normalized_texts:
        return np.zeros((0, 0), dtype=np.float32)

    unique_texts: list[str] = []
    positions: dict[str, list[int]] = {}
    for index, text in enumerate(normalized_texts):
        if text not in positions:
            positions[text] = []
            unique_texts.append(text)
        positions[text].append(index)

    keys = {
        text: embedding_cache_key(
            text,
            model_id=model_id,
            revision=revision,
            prefix=prefix,
        )
        for text in unique_texts
    }
    vectors_by_text: dict[str, np.ndarray] = {}
    missing_texts: list[str] = []
    for text in unique_texts:
        cached = (
            _read_cached_vector(
                cache_root,
                key=keys[text],
                model_id=model_id,
                revision=revision,
                prefix=prefix,
                normalized_text=text,
            )
            if cache
            else None
        )
        if cached is None:
            missing_texts.append(text)
        else:
            vectors_by_text[text] = cached

    dimension: int | None = next(
        (int(vector.shape[0]) for vector in vectors_by_text.values()), None
    )

    if missing_texts:
        model = encoder if encoder is not None else _load_model(model_id, revision)
        encoded_inputs = [prefix + text for text in missing_texts]
        raw_vectors = model.encode(
            encoded_inputs,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        encoded = _normalize_encoded_rows(raw_vectors, len(missing_texts))
        missing_dimension = int(encoded.shape[1])
        if dimension is not None and dimension != missing_dimension:
            raise EmbeddingCacheError(
                "cached embedding dimension "
                f"{dimension} does not match encoder dimension {missing_dimension}"
            )
        dimension = missing_dimension
        for text, vector in zip(missing_texts, encoded, strict=True):
            row = np.ascontiguousarray(vector, dtype=np.float32)
            vectors_by_text[text] = row
            if cache:
                _write_cached_vector(
                    cache_root,
                    key=keys[text],
                    model_id=model_id,
                    revision=revision,
                    prefix=prefix,
                    normalized_text=text,
                    vector=row,
                )

    if dimension is None:
        raise EmbeddingError("could not determine embedding dimension")

    result = np.empty((len(normalized_texts), dimension), dtype=np.float32)
    for text, indexes in positions.items():
        vector = vectors_by_text[text]
        for index in indexes:
            result[index] = vector
    return result

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .bm25 import ScoredChunk

DEFAULT_K_VALUES = (1, 5, 10)
VALID_LANGUAGES = ("en", "es")


def _validate_k(k: object) -> int:
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"k must be an integer, got {type(k).__name__}")
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    return k


def _validate_k_values(k_values: object) -> tuple[int, ...]:
    if isinstance(k_values, (str, bytes)) or not isinstance(k_values, Iterable):
        raise TypeError(
            f"k_values must be an iterable of integers, got {type(k_values).__name__}"
        )
    values = tuple(_validate_k(k) for k in k_values)
    if not values:
        raise ValueError("k_values must contain at least one cutoff")
    if len(set(values)) != len(values):
        raise ValueError("k_values must be unique")
    return values


def _validate_page(entry: object, label: str) -> str:
    if not isinstance(entry, str) or not entry.strip():
        raise TypeError(f"{label} must contain non-empty strings, got {entry!r}")
    return entry


def _unique_pages(pages: object, label: str) -> list[str]:
    if isinstance(pages, (str, bytes)) or not isinstance(pages, Iterable):
        raise TypeError(
            f"{label} must be an iterable of page paths, got {type(pages).__name__}"
        )
    seen: set[str] = set()
    unique: list[str] = []
    for entry in pages:
        page = _validate_page(entry, label)
        if page in seen:
            continue
        seen.add(page)
        unique.append(page)
    return unique


def _relevant_pages(relevant_pages: object) -> set[str]:
    unique = _unique_pages(relevant_pages, "relevant_pages")
    if not unique:
        raise ValueError("relevant_pages must contain at least one page path")
    return set(unique)


def collapse_pages(ranked_chunks: Iterable[ScoredChunk]) -> list[str]:
    """Convert a chunk ranking to unique page paths, keeping first occurrence."""
    if isinstance(ranked_chunks, (str, bytes)) or not isinstance(
        ranked_chunks, Iterable
    ):
        raise TypeError(
            "ranked_chunks must be an iterable of ScoredChunk records, "
            f"got {type(ranked_chunks).__name__}"
        )
    seen: set[str] = set()
    pages: list[str] = []
    for entry in ranked_chunks:
        if not isinstance(entry, ScoredChunk):
            raise TypeError(
                "ranked_chunks must contain ScoredChunk records, "
                f"got {type(entry).__name__}"
            )
        page = entry.page_path
        if page in seen:
            continue
        seen.add(page)
        pages.append(page)
    return pages


def recall_at_k(
    ranked_pages: Iterable[str],
    relevant_pages: Iterable[str],
    k: int,
) -> float:
    """Fraction of unique relevant pages found in the first ``k`` unique pages.

    Duplicate ranked pages count once at their first position; duplicate
    relevant pages count once in the denominator.
    """
    cutoff = _validate_k(k)
    relevant = _relevant_pages(relevant_pages)
    ranked = _unique_pages(ranked_pages, "ranked_pages")
    if cutoff == 0:
        return 0.0
    found = sum(1 for page in ranked[:cutoff] if page in relevant)
    return found / len(relevant)


def reciprocal_rank(
    ranked_pages: Iterable[str],
    relevant_pages: Iterable[str],
) -> float:
    """Reciprocal of the 1-based rank of the first relevant page, else 0.0."""
    relevant = _relevant_pages(relevant_pages)
    ranked = _unique_pages(ranked_pages, "ranked_pages")
    for rank, page in enumerate(ranked, start=1):
        if page in relevant:
            return 1.0 / rank
    return 0.0


def score_ranking(
    ranked_pages: Iterable[str],
    relevant_pages: Iterable[str],
    k_values: Sequence[int] = DEFAULT_K_VALUES,
) -> dict[str, float]:
    """Return ``recall@k`` values and ``mrr`` for one question."""
    cutoffs = _validate_k_values(k_values)
    pages = _unique_pages(ranked_pages, "ranked_pages")
    relevant = _relevant_pages(relevant_pages)
    metrics: dict[str, float] = {
        f"recall@{k}": recall_at_k(pages, relevant, k) for k in cutoffs
    }
    metrics["mrr"] = reciprocal_rank(pages, relevant)
    return metrics


def aggregate_metrics(
    records: Sequence[Mapping[str, Any]],
    k_values: Sequence[int] = DEFAULT_K_VALUES,
) -> dict[str, dict[str, Any]]:
    """Average per-question metrics overall and per query language.

    Each record must contain ``language``, ``ranked_pages`` and
    ``relevant_pages``. Groups are ``overall`` plus every language present,
    sorted by language code.
    """
    cutoffs = _validate_k_values(k_values)
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    if not records:
        raise ValueError("records must contain at least one question")

    grouped: dict[str, list[dict[str, float]]] = {"overall": []}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(
                f"record {index} must be a mapping, got {type(record).__name__}"
            )
        for field in ("language", "ranked_pages", "relevant_pages"):
            if field not in record:
                raise ValueError(f"record {index} field {field!r}: missing")
        language = record["language"]
        if not isinstance(language, str) or language not in VALID_LANGUAGES:
            raise ValueError(
                f"record {index} field 'language': must be one of "
                f"{list(VALID_LANGUAGES)!r}, got {language!r}"
            )
        scores = score_ranking(
            record["ranked_pages"],
            record["relevant_pages"],
            cutoffs,
        )
        grouped["overall"].append(scores)
        grouped.setdefault(language, []).append(scores)

    metric_names = [f"recall@{k}" for k in cutoffs] + ["mrr"]
    summary: dict[str, dict[str, Any]] = {}
    for group in ["overall", *sorted(name for name in grouped if name != "overall")]:
        rows = grouped[group]
        entry: dict[str, Any] = {"questions": len(rows)}
        for name in metric_names:
            entry[name] = sum(row[name] for row in rows) / len(rows)
        summary[group] = entry
    return summary


def latency_summary(samples_ms: Sequence[float]) -> dict[str, float]:
    """Summarize latency samples in milliseconds.

    ``p95_ms`` uses the nearest-rank method: the smallest observed sample
    with at least 95% of samples at or below it.
    """
    if isinstance(samples_ms, (str, bytes)) or not isinstance(samples_ms, Sequence):
        raise TypeError("samples_ms must be a sequence of numbers")
    if not samples_ms:
        raise ValueError("samples_ms must contain at least one sample")
    values: list[float] = []
    for index, sample in enumerate(samples_ms):
        if isinstance(sample, bool) or not isinstance(sample, (int, float)):
            raise TypeError(
                f"samples_ms[{index}] must be a number, got {type(sample).__name__}"
            )
        value = float(sample)
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                f"samples_ms[{index}] must be a finite non-negative number, "
                f"got {sample!r}"
            )
        values.append(value)
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return {
        "runs": len(ordered),
        "median_ms": round(statistics.median(ordered), 4),
        "p95_ms": round(ordered[rank - 1], 4),
        "min_ms": round(ordered[0], 4),
        "max_ms": round(ordered[-1], 4),
    }

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

Language = Literal["en", "es"]

_ALLOWED_FIELDS = {"id", "query", "language", "relevant_pages"}
_VALID_LANGUAGES = ("en", "es")


class QuestionValidationError(ValueError):
    """Raised when an evaluation question file is invalid."""


@dataclass(frozen=True)
class Question:
    id: str
    query: str
    language: Language
    relevant_pages: list[str]


def _record_label(index: int, record: dict[str, Any]) -> str:
    record_id = record.get("id")
    if isinstance(record_id, str) and record_id.strip():
        return f"record {index} (id={record_id!r})"
    return f"record {index}"


def _error(
    index: int,
    record: dict[str, Any],
    field: str,
    message: str,
) -> QuestionValidationError:
    return QuestionValidationError(
        f"{_record_label(index, record)} field {field!r}: {message}"
    )


def _validate_page_path(
    page: str,
    index: int,
    record: dict[str, Any],
    corpus_root: Path,
) -> None:
    page_path = Path(page)
    if page_path.is_absolute() or ".." in page_path.parts:
        raise _error(
            index,
            record,
            "relevant_pages",
            f"page path must be relative and stay inside the corpus: {page!r}",
        )

    candidate = (corpus_root / page_path).resolve()
    try:
        candidate.relative_to(corpus_root)
    except ValueError as exc:
        raise _error(
            index,
            record,
            "relevant_pages",
            f"page path must stay inside the corpus: {page!r}",
        ) from exc

    if candidate.suffix != ".mdx":
        raise _error(
            index,
            record,
            "relevant_pages",
            f"page path must reference an .mdx page: {page!r}",
        )
    if not candidate.is_file():
        raise _error(
            index,
            record,
            "relevant_pages",
            f"page does not exist in the checked-out corpus: {page!r}",
        )


def load_questions(path: Path, corpus_root: Path) -> list[Question]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise QuestionValidationError(
            "Questions file must contain a JSON array of question records"
        )
    if not raw:
        raise QuestionValidationError(
            "Questions file must contain at least one question record"
        )

    corpus_root_path = Path(corpus_root)
    if not corpus_root_path.is_dir():
        raise QuestionValidationError(
            f"Corpus root directory not found: {corpus_root_path}"
        )
    resolved_root = corpus_root_path.resolve()

    questions: list[Question] = []
    seen_ids: dict[str, int] = {}

    for index, record in enumerate(raw):
        if not isinstance(record, dict):
            raise QuestionValidationError(
                f"record {index}: expected an object, got {type(record).__name__}"
            )

        unknown_fields = sorted(set(record) - _ALLOWED_FIELDS)
        if unknown_fields:
            field = unknown_fields[0]
            raise _error(index, record, field, "unexpected field")

        record_id = record.get("id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise _error(index, record, "id", "must be a non-empty string")
        if record_id in seen_ids:
            raise _error(
                index,
                record,
                "id",
                f"duplicate id {record_id!r} (first used by record {seen_ids[record_id]})",
            )
        seen_ids[record_id] = index

        query = record.get("query")
        if not isinstance(query, str) or not query.strip():
            raise _error(index, record, "query", "must be a non-empty string")

        language = record.get("language")
        if not isinstance(language, str) or language not in _VALID_LANGUAGES:
            raise _error(
                index,
                record,
                "language",
                f"must be one of {list(_VALID_LANGUAGES)!r}, got {language!r}",
            )

        pages = record.get("relevant_pages")
        if not isinstance(pages, list) or not pages:
            raise _error(
                index,
                record,
                "relevant_pages",
                "must contain at least one page path",
            )

        validated_pages: list[str] = []
        seen_pages: set[str] = set()
        for page in pages:
            if not isinstance(page, str) or not page.strip():
                raise _error(
                    index,
                    record,
                    "relevant_pages",
                    "page paths must be non-empty strings",
                )
            if page in seen_pages:
                raise _error(
                    index,
                    record,
                    "relevant_pages",
                    f"duplicate page path {page!r}",
                )
            seen_pages.add(page)
            _validate_page_path(page, index, record, resolved_root)
            validated_pages.append(page)

        questions.append(
            Question(
                id=record_id,
                query=query,
                language=language,
                relevant_pages=validated_pages,
            )
        )

    return questions

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

TOKENIZER_ID = "nfkc-lower-alnum"

_CHUNKER_NAMES = ("fixed", "header")
_REQUIRED_FIELDS = (
    "chunk_id",
    "page_path",
    "heading_path",
    "text",
    "start_offset",
    "end_offset",
    "chunker",
    "config",
)
_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$")
_CLOSING_HASHES_RE = re.compile(r"[ \t]+#+$")


class ChunkSchemaError(ValueError):
    """Raised when a serialized chunk record does not match the shared schema."""


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class Heading:
    level: int
    title: str
    start_offset: int
    path: tuple[str, ...]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    page_path: str
    heading_path: tuple[str, ...]
    text: str
    start_offset: int
    end_offset: int
    chunker: str
    config: dict[str, Any]

    def __post_init__(self) -> None:
        validate_chunk_record(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "page_path": self.page_path,
            "heading_path": list(self.heading_path),
            "text": self.text,
            "start_offset": self.start_offset,
            "end_offset": self.end_offset,
            "chunker": self.chunker,
            "config": dict(self.config),
        }

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "Chunk":
        validate_chunk_record(record)
        return cls(
            chunk_id=record["chunk_id"],
            page_path=record["page_path"],
            heading_path=tuple(record["heading_path"]),
            text=record["text"],
            start_offset=record["start_offset"],
            end_offset=record["end_offset"],
            chunker=record["chunker"],
            config=dict(record["config"]),
        )


def _schema_error(field: str, message: str) -> ChunkSchemaError:
    return ChunkSchemaError(f"chunk field {field!r}: {message}")


def validate_chunk_record(record: Mapping[str, Any]) -> None:
    if not isinstance(record, Mapping):
        raise ChunkSchemaError(
            f"chunk record must be an object, got {type(record).__name__}"
        )

    for field in _REQUIRED_FIELDS:
        if field not in record:
            raise _schema_error(field, "missing required field")

    for field in sorted(set(record) - set(_REQUIRED_FIELDS)):
        raise _schema_error(field, "unexpected field")

    for field in ("chunk_id", "page_path"):
        value = record[field]
        if not isinstance(value, str) or not value:
            raise _schema_error(field, "must be a non-empty string")

    heading_path = record["heading_path"]
    if not isinstance(heading_path, list) or not all(
        isinstance(item, str) for item in heading_path
    ):
        raise _schema_error("heading_path", "must be a list of strings")

    text = record["text"]
    if not isinstance(text, str) or not text.strip():
        raise _schema_error("text", "must be a non-empty string")

    start_offset = record["start_offset"]
    if (
        isinstance(start_offset, bool)
        or not isinstance(start_offset, int)
        or start_offset < 0
    ):
        raise _schema_error("start_offset", "must be a non-negative integer")

    end_offset = record["end_offset"]
    if (
        isinstance(end_offset, bool)
        or not isinstance(end_offset, int)
        or end_offset <= start_offset
    ):
        raise _schema_error(
            "end_offset", "must be an integer greater than start_offset"
        )

    if end_offset - start_offset != len(text):
        raise _schema_error(
            "text",
            "length must equal end_offset - start_offset",
        )

    chunker = record["chunker"]
    if not isinstance(chunker, str) or chunker not in _CHUNKER_NAMES:
        raise _schema_error(
            "chunker", f"must be one of {list(_CHUNKER_NAMES)!r}, got {chunker!r}"
        )

    config = record["config"]
    if not isinstance(config, dict):
        raise _schema_error("config", "must be an object")


def normalize_token(raw: str) -> str:
    return unicodedata.normalize("NFKC", raw).lower()


def tokenize_with_offsets(text: str) -> list[Token]:
    tokens: list[Token] = []
    start: int | None = None
    for index, char in enumerate(text):
        if char.isalnum():
            if start is None:
                start = index
            continue
        if start is not None and unicodedata.category(char).startswith("M"):
            continue
        if start is not None:
            raw = text[start:index]
            tokens.append(Token(normalize_token(raw), start, index))
            start = None
    if start is not None:
        raw = text[start:]
        tokens.append(Token(normalize_token(raw), start, len(text)))
    return tokens


def tokenize(text: str) -> list[str]:
    return [token.text for token in tokenize_with_offsets(text)]


def body_start_offset(text: str) -> int:
    if not (text.startswith("---\n") or text.startswith("---\r\n")):
        return 0

    position = 0
    first_line_end = text.find("\n")
    position = first_line_end + 1

    for line in text[position:].splitlines(keepends=True):
        if line.rstrip("\r\n") == "---":
            return position + len(line)
        position += len(line)
    return 0


def parse_headings(text: str) -> list[Heading]:
    headings: list[Heading] = []
    stack: list[tuple[int, str]] = []
    fence_char: str | None = None
    fence_length = 0

    position = body_start_offset(text)
    for line in text[position:].splitlines(keepends=True):
        line_offset = position
        position += len(line)
        content = line.rstrip("\r\n")

        stripped = content.strip()
        if fence_char is None:
            candidate = content.lstrip(" ")
            if (
                len(content) - len(candidate) <= 3
                and (candidate.startswith("```") or candidate.startswith("~~~"))
            ):
                fence_char = candidate[0]
                fence_length = len(candidate) - len(candidate.lstrip(fence_char))
                continue
        else:
            if (
                stripped
                and len(stripped) >= fence_length
                and set(stripped) == {fence_char}
            ):
                fence_char = None
                fence_length = 0
                continue
            continue

        match = _HEADING_RE.match(content)
        if match is None:
            continue

        level = len(match.group(1))
        title = (match.group(2) or "").strip()
        title = _CLOSING_HASHES_RE.sub("", title).strip()

        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))

        headings.append(
            Heading(
                level=level,
                title=title,
                start_offset=line_offset,
                path=tuple(item_title for _, item_title in stack),
            )
        )

    return headings

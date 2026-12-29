from __future__ import annotations

import unicodedata
from dataclasses import dataclass

TOKENIZER_ID = "nfkc-lower-alnum"


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int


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

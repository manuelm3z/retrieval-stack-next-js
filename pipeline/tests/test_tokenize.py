from __future__ import annotations

from retrieval_stack.tokenize import TOKENIZER_ID, normalize_token, tokenize


def test_tokenizer_id_is_stable() -> None:
    assert TOKENIZER_ID == "nfkc-lower-alnum"


def test_tokenize_folds_case_and_splits_punctuation() -> None:
    assert tokenize("¡Hola, MUNDO! ¿Cómo estás? — Next.js_v2") == [
        "hola",
        "mundo",
        "cómo",
        "estás",
        "next",
        "js",
        "v2",
    ]


def test_tokenize_keeps_spanish_accents_and_normalizes_composed_forms() -> None:
    assert tokenize("El café cuesta 3€; la caché está lista.") == [
        "el",
        "café",
        "cuesta",
        "3",
        "la",
        "caché",
        "está",
        "lista",
    ]
    assert tokenize("cafe\u0301") == ["café"]
    assert normalize_token("Cafe\u0301") == "café"


def test_tokenize_applies_nfkc_normalization() -> None:
    assert tokenize("ＡＢＣ ﬁ") == ["abc", "fi"]


def test_tokenize_returns_empty_list_for_empty_or_punctuation_only_text() -> None:
    assert tokenize("") == []
    assert tokenize("   ") == []
    assert tokenize("¡¡¿¿...---!!!") == []

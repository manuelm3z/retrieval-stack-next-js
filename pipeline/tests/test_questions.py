import json
from pathlib import Path

import pytest

from retrieval_stack.questions import (
    Question,
    QuestionValidationError,
    load_questions,
)


@pytest.fixture
def corpus_root(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    (root / "docs" / "01-app").mkdir(parents=True)
    (root / "docs" / "01-app" / "installation.mdx").write_text(
        "# Installation\n", encoding="utf-8"
    )
    (root / "docs" / "01-app" / "caching.mdx").write_text(
        "# Caching\n", encoding="utf-8"
    )
    (root / "docs" / "notes.txt").write_text("not a page\n", encoding="utf-8")
    return root


def _write_questions(tmp_path: Path, records: object) -> Path:
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def _valid_record(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "id": "q001",
        "query": "How do I install Next.js?",
        "language": "en",
        "relevant_pages": ["docs/01-app/installation.mdx"],
    }
    record.update(overrides)
    return record


def test_load_questions_accepts_valid_mixed_language_records(
    tmp_path: Path, corpus_root: Path
) -> None:
    path = _write_questions(
        tmp_path,
        [
            _valid_record(),
            _valid_record(
                id="q002",
                query="¿Cómo funciona el cacheo?",
                language="es",
                relevant_pages=[
                    "docs/01-app/caching.mdx",
                    "docs/01-app/installation.mdx",
                ],
            ),
        ],
    )

    questions = load_questions(path, corpus_root)

    assert questions == [
        Question(
            id="q001",
            query="How do I install Next.js?",
            language="en",
            relevant_pages=["docs/01-app/installation.mdx"],
        ),
        Question(
            id="q002",
            query="¿Cómo funciona el cacheo?",
            language="es",
            relevant_pages=[
                "docs/01-app/caching.mdx",
                "docs/01-app/installation.mdx",
            ],
        ),
    ]


def test_rejects_empty_relevant_pages(
    tmp_path: Path, corpus_root: Path
) -> None:
    path = _write_questions(
        tmp_path, [_valid_record(relevant_pages=[])]
    )

    with pytest.raises(
        QuestionValidationError,
        match=r"record 0 \(id='q001'\) field 'relevant_pages'",
    ):
        load_questions(path, corpus_root)


def test_rejects_duplicate_ids(tmp_path: Path, corpus_root: Path) -> None:
    path = _write_questions(
        tmp_path, [_valid_record(), _valid_record()]
    )

    with pytest.raises(
        QuestionValidationError,
        match=r"record 1 \(id='q001'\) field 'id': duplicate id 'q001'",
    ):
        load_questions(path, corpus_root)


def test_rejects_invalid_language(tmp_path: Path, corpus_root: Path) -> None:
    path = _write_questions(
        tmp_path, [_valid_record(language="fr")]
    )

    with pytest.raises(
        QuestionValidationError,
        match=r"record 0 \(id='q001'\) field 'language'",
    ):
        load_questions(path, corpus_root)


def test_rejects_empty_query(tmp_path: Path, corpus_root: Path) -> None:
    path = _write_questions(tmp_path, [_valid_record(query="   ")])

    with pytest.raises(
        QuestionValidationError,
        match=r"record 0 \(id='q001'\) field 'query'",
    ):
        load_questions(path, corpus_root)


def test_rejects_path_outside_corpus(
    tmp_path: Path, corpus_root: Path
) -> None:
    outside = tmp_path / "outside.mdx"
    outside.write_text("# Outside\n", encoding="utf-8")
    path = _write_questions(
        tmp_path,
        [_valid_record(relevant_pages=["../outside.mdx"])],
    )

    with pytest.raises(
        QuestionValidationError,
        match=r"record 0 \(id='q001'\) field 'relevant_pages'",
    ):
        load_questions(path, corpus_root)


def test_rejects_absolute_page_path(
    tmp_path: Path, corpus_root: Path
) -> None:
    path = _write_questions(
        tmp_path,
        [_valid_record(relevant_pages=[str(corpus_root / "docs" / "01-app" / "installation.mdx")])],
    )

    with pytest.raises(
        QuestionValidationError,
        match=r"record 0 \(id='q001'\) field 'relevant_pages'",
    ):
        load_questions(path, corpus_root)


def test_rejects_missing_page(tmp_path: Path, corpus_root: Path) -> None:
    path = _write_questions(
        tmp_path, [_valid_record(relevant_pages=["docs/01-app/missing.mdx"])]
    )

    with pytest.raises(
        QuestionValidationError,
        match=r"record 0 \(id='q001'\) field 'relevant_pages'.*does not exist",
    ):
        load_questions(path, corpus_root)


def test_rejects_non_mdx_page(tmp_path: Path, corpus_root: Path) -> None:
    path = _write_questions(
        tmp_path, [_valid_record(relevant_pages=["docs/notes.txt"])]
    )

    with pytest.raises(
        QuestionValidationError,
        match=r"record 0 \(id='q001'\) field 'relevant_pages'.*\.mdx",
    ):
        load_questions(path, corpus_root)


def test_rejects_duplicate_page_paths(
    tmp_path: Path, corpus_root: Path
) -> None:
    page = "docs/01-app/installation.mdx"
    path = _write_questions(
        tmp_path, [_valid_record(relevant_pages=[page, page])]
    )

    with pytest.raises(
        QuestionValidationError,
        match=r"record 0 \(id='q001'\) field 'relevant_pages'.*duplicate",
    ):
        load_questions(path, corpus_root)


def test_rejects_unknown_field(tmp_path: Path, corpus_root: Path) -> None:
    record = _valid_record()
    record["notes"] = "extra"
    path = _write_questions(tmp_path, [record])

    with pytest.raises(
        QuestionValidationError,
        match=r"record 0 \(id='q001'\) field 'notes'",
    ):
        load_questions(path, corpus_root)


def test_rejects_non_array_top_level(tmp_path: Path, corpus_root: Path) -> None:
    path = _write_questions(tmp_path, {"questions": [_valid_record()]})

    with pytest.raises(QuestionValidationError, match="JSON array"):
        load_questions(path, corpus_root)

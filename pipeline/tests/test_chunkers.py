import json
import unicodedata
from pathlib import Path

import pytest

from retrieval_stack.chunkers import (
    DEFAULT_CHUNK_SIZE_TOKENS,
    DEFAULT_OVERLAP_TOKENS,
    build_chunk_report,
    chunk_corpus,
    chunk_fixed,
    chunk_header,
    chunk_page,
    summarize_chunks,
)
from retrieval_stack.chunks import (
    Chunk,
    ChunkSchemaError,
    body_start_offset,
    parse_headings,
    validate_chunk_record,
)
from retrieval_stack.tokenize import (
    TOKENIZER_ID,
    tokenize,
    tokenize_with_offsets,
)


def _record(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "chunk_id": "docs/page.mdx::fixed::0000",
        "page_path": "docs/page.mdx",
        "heading_path": ["Guide", "Setup"],
        "text": "hello world",
        "start_offset": 10,
        "end_offset": 21,
        "chunker": "fixed",
        "config": {
            "chunk_size_tokens": 10,
            "overlap_tokens": 2,
            "tokenizer": TOKENIZER_ID,
        },
    }
    record.update(overrides)
    return record


def test_tokenize_normalizes_case_and_splits_punctuation() -> None:
    assert tokenize("¡Hola, MUNDO! café\nnext.js") == [
        "hola",
        "mundo",
        "café",
        "next",
        "js",
    ]


def test_tokenize_applies_nfkc_normalization() -> None:
    assert tokenize("ＡＢＣ ﬁ") == ["abc", "fi"]


def test_tokenize_with_offsets_preserves_original_spans() -> None:
    text = "  ¡Hola,  mundo!\n"

    tokens = tokenize_with_offsets(text)

    assert [(token.text, token.start, token.end) for token in tokens] == [
        ("hola", 3, 7),
        ("mundo", 10, 15),
    ]
    for token in tokens:
        source_slice = text[token.start : token.end]
        assert unicodedata.normalize("NFKC", source_slice).lower() == token.text


def test_tokenize_returns_empty_list_for_empty_text() -> None:
    assert tokenize("") == []
    assert tokenize("!!! ¿¿¿ ...") == []
    assert tokenize_with_offsets("") == []


def test_body_start_offset_skips_frontmatter() -> None:
    text = "---\ntitle: Example\ndescription: test\n---\n# Title\nBody\n"

    assert body_start_offset(text) == text.index("# Title")


def test_body_start_offset_handles_crlf_frontmatter() -> None:
    text = "---\r\ntitle: Example\r\n---\r\n# Title\r\nBody\r\n"

    assert body_start_offset(text) == text.index("# Title")


def test_body_start_offset_without_complete_frontmatter_is_zero() -> None:
    assert body_start_offset("") == 0
    assert body_start_offset("# Title\nBody\n") == 0
    assert body_start_offset("---\ntitle: Unclosed\n") == 0


def test_parse_headings_preserves_nested_ancestry_and_ignores_code_fences() -> None:
    text = (
        "---\ntitle: X\n---\n"
        "Preamble\n"
        "# Guide\n"
        "intro\n"
        "```md\n# Not a heading\n```\n"
        "## Setup\n"
        "### Env\n"
        "## Advanced ##\n"
        "#### Deep\n"
    )

    headings = parse_headings(text)

    assert [(h.level, h.title, h.path) for h in headings] == [
        (1, "Guide", ("Guide",)),
        (2, "Setup", ("Guide", "Setup")),
        (3, "Env", ("Guide", "Setup", "Env")),
        (2, "Advanced", ("Guide", "Advanced")),
        (4, "Deep", ("Guide", "Advanced", "Deep")),
    ]
    assert headings[0].start_offset == text.index("# Guide")


def test_parse_headings_ignores_hashtags_without_heading_space() -> None:
    text = "#hashtag is not a heading\n# Real heading\n"

    headings = parse_headings(text)

    assert [(h.level, h.title) for h in headings] == [(1, "Real heading")]


def test_chunk_round_trips_through_shared_record_schema() -> None:
    record = _record()

    validate_chunk_record(record)
    chunk = Chunk.from_dict(record)

    assert chunk.heading_path == ("Guide", "Setup")
    assert chunk.to_dict() == record
    assert Chunk.from_dict(chunk.to_dict()) == chunk


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"chunk_id": ""}, "chunk_id"),
        ({"page_path": ""}, "page_path"),
        ({"heading_path": "Guide"}, "heading_path"),
        ({"heading_path": [1]}, "heading_path"),
        ({"text": "   "}, "text"),
        ({"start_offset": -1}, "start_offset"),
        ({"end_offset": 9}, "end_offset"),
        ({"end_offset": 22}, "text"),
        ({"chunker": "unknown"}, "chunker"),
        ({"config": []}, "config"),
        ({"extra": True}, "extra"),
    ],
)
def test_validate_chunk_record_rejects_invalid_fields(
    overrides: dict[str, object], field: str
) -> None:
    with pytest.raises(ChunkSchemaError, match=field):
        validate_chunk_record(_record(**overrides))


def test_validate_chunk_record_reports_missing_field() -> None:
    record = _record()
    del record["heading_path"]

    with pytest.raises(ChunkSchemaError, match="heading_path"):
        validate_chunk_record(record)


def _assert_valid_chunks(source: str, chunks: list[Chunk]) -> None:
    ids = [chunk.chunk_id for chunk in chunks]
    assert len(ids) == len(set(ids))
    for chunk in chunks:
        validate_chunk_record(chunk.to_dict())
        assert 0 <= chunk.start_offset < chunk.end_offset <= len(source)
        assert source[chunk.start_offset : chunk.end_offset] == chunk.text
        assert chunk.text == chunk.text.strip()
        json.dumps(chunk.to_dict())


def test_fixed_chunker_returns_no_chunks_for_empty_or_frontmatter_only_pages() -> None:
    assert chunk_fixed("docs/empty.mdx", "") == []
    assert chunk_fixed("docs/empty.mdx", "   \n\n") == []
    assert chunk_fixed("docs/frontmatter.mdx", "---\ntitle: Only\n---\n") == []


def test_fixed_chunker_short_page_returns_one_chunk() -> None:
    source = "# Title\n\nShort body.\n"

    chunks = chunk_fixed("docs/short.mdx", source)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_id == "docs/short.mdx::fixed::0000"
    assert chunk.page_path == "docs/short.mdx"
    assert chunk.chunker == "fixed"
    assert chunk.heading_path == ("Title",)
    assert chunk.text == "Title\n\nShort body"
    assert chunk.config == {
        "chunk_size_tokens": DEFAULT_CHUNK_SIZE_TOKENS,
        "overlap_tokens": DEFAULT_OVERLAP_TOKENS,
        "tokenizer": TOKENIZER_ID,
    }
    _assert_valid_chunks(source, chunks)


def test_fixed_chunker_splits_long_text_into_overlapping_windows() -> None:
    source = "a0 a1 a2 a3 a4 a5 a6 a7 a8 a9"

    chunks = chunk_fixed(
        "docs/long.mdx", source, chunk_size_tokens=4, overlap_tokens=2
    )

    assert [tokenize(chunk.text) for chunk in chunks] == [
        ["a0", "a1", "a2", "a3"],
        ["a2", "a3", "a4", "a5"],
        ["a4", "a5", "a6", "a7"],
        ["a6", "a7", "a8", "a9"],
    ]
    assert [chunk.text for chunk in chunks] == [
        "a0 a1 a2 a3",
        "a2 a3 a4 a5",
        "a4 a5 a6 a7",
        "a6 a7 a8 a9",
    ]
    assert [chunk.chunk_id for chunk in chunks] == [
        f"docs/long.mdx::fixed::{index:04d}" for index in range(4)
    ]
    assert chunks == chunk_fixed(
        "docs/long.mdx", source, chunk_size_tokens=4, overlap_tokens=2
    )
    _assert_valid_chunks(source, chunks)


@pytest.mark.parametrize(
    "options",
    [
        {"chunk_size_tokens": 0},
        {"chunk_size_tokens": 4, "overlap_tokens": -1},
        {"chunk_size_tokens": 4, "overlap_tokens": 4},
        {"chunk_size_tokens": 4, "overlap_tokens": 5},
    ],
)
def test_fixed_chunker_rejects_invalid_window_config(options: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        chunk_fixed("docs/page.mdx", "one two three", **options)


def test_fixed_chunker_skips_frontmatter_and_tracks_active_heading_path() -> None:
    source = (
        "---\ntitle: Front\n---\n"
        "# Guide\nintro body\n"
        "## Setup\nmore words here\n"
    )

    chunks = chunk_fixed(
        "docs/guide.mdx", source, chunk_size_tokens=3, overlap_tokens=0
    )

    assert [chunk.text for chunk in chunks] == [
        "Guide\nintro body",
        "Setup\nmore words",
        "here",
    ]
    assert [chunk.heading_path for chunk in chunks] == [
        ("Guide",),
        ("Guide", "Setup"),
        ("Guide", "Setup"),
    ]
    assert all("title: Front" not in chunk.text for chunk in chunks)
    assert chunks[0].start_offset > 0
    assert chunks[1].start_offset == source.index("Setup")
    _assert_valid_chunks(source, chunks)


def test_header_chunker_returns_no_chunks_for_empty_or_frontmatter_only_pages() -> None:
    assert chunk_header("docs/empty.mdx", "") == []
    assert chunk_header("docs/empty.mdx", "   \n\n") == []
    assert chunk_header("docs/frontmatter.mdx", "---\ntitle: Only\n---\n") == []


def test_header_chunker_short_page_returns_one_chunk() -> None:
    source = "# Title\n\nShort body.\n"

    chunks = chunk_header("docs/short.mdx", source)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_id == "docs/short.mdx::header::0000"
    assert chunk.page_path == "docs/short.mdx"
    assert chunk.chunker == "header"
    assert chunk.heading_path == ("Title",)
    assert chunk.text == "# Title\n\nShort body."
    assert chunk.start_offset == 0
    assert chunk.end_offset == len(source) - 1
    assert chunk.config == {
        "heading_levels": [1, 2, 3, 4, 5, 6],
        "include_heading_line": True,
        "tokenizer": TOKENIZER_ID,
    }
    _assert_valid_chunks(source, chunks)


def test_header_chunker_preserves_nested_heading_ancestry_and_all_text() -> None:
    source = (
        "Preamble text.\n\n"
        "# Guide\n\n"
        "Intro under guide.\n\n"
        "## Setup\n\n"
        "Setup details.\n\n"
        "### Environment\n\n"
        "Env details.\n\n"
        "## Advanced\n\n"
        "Advanced details.\n"
    )

    chunks = chunk_header("docs/guide.mdx", source)

    assert [(chunk.heading_path, chunk.text) for chunk in chunks] == [
        ((), "Preamble text."),
        (("Guide",), "# Guide\n\nIntro under guide."),
        (("Guide", "Setup"), "## Setup\n\nSetup details."),
        (("Guide", "Setup", "Environment"), "### Environment\n\nEnv details."),
        (("Guide", "Advanced"), "## Advanced\n\nAdvanced details."),
    ]
    assert [token for chunk in chunks for token in tokenize(chunk.text)] == tokenize(
        source
    )
    assert chunks == chunk_header("docs/guide.mdx", source)
    _assert_valid_chunks(source, chunks)


def test_header_chunker_skips_frontmatter_and_headings_inside_code_fences() -> None:
    source = (
        "---\ntitle: Front matter\ndescription: ignored\n---\n"
        "# Guide\n\n"
        "Before code.\n\n"
        "```md\n"
        "# Not a heading\n"
        "## Also not a heading\n"
        "```\n\n"
        "After code.\n\n"
        "## Next section\n\n"
        "Next body.\n"
    )

    chunks = chunk_header("docs/guide.mdx", source)

    assert [chunk.heading_path for chunk in chunks] == [
        ("Guide",),
        ("Guide", "Next section"),
    ]
    assert "title: Front matter" not in chunks[0].text
    assert "# Not a heading" in chunks[0].text
    assert chunks[0].text.startswith("# Guide")
    assert chunks[0].text.endswith("After code.")
    assert chunks[0].start_offset == source.index("# Guide")
    _assert_valid_chunks(source, chunks)


def test_header_chunker_handles_heading_level_jumps() -> None:
    source = "# A\n#### D\ntext\n## B\nmore\n### C\nlast\n"

    chunks = chunk_header("docs/page.mdx", source)

    assert [chunk.heading_path for chunk in chunks] == [
        ("A",),
        ("A", "D"),
        ("A", "B"),
        ("A", "B", "C"),
    ]
    _assert_valid_chunks(source, chunks)


def test_chunkers_share_valid_schema_and_are_selectable() -> None:
    source = (
        "---\ntitle: X\n---\n"
        "# Guide\n"
        "Body with several words for chunking.\n"
        "## Setup\n"
        "More text.\n"
    )

    header_chunks = chunk_header("docs/page.mdx", source)
    fixed_chunks = chunk_fixed(
        "docs/page.mdx", source, chunk_size_tokens=3, overlap_tokens=1
    )

    for chunks in (header_chunks, fixed_chunks):
        _assert_valid_chunks(source, chunks)
        for chunk in chunks:
            assert Chunk.from_dict(chunk.to_dict()) == chunk

    assert header_chunks != fixed_chunks
    assert chunk_page("docs/page.mdx", source, chunker="header") == header_chunks
    assert (
        chunk_page(
            "docs/page.mdx",
            source,
            chunker="fixed",
            chunk_size_tokens=3,
            overlap_tokens=1,
        )
        == fixed_chunks
    )
    with pytest.raises(ValueError, match="unknown chunker"):
        chunk_page("docs/page.mdx", source, chunker="other")


def test_chunk_corpus_and_summary_use_relative_mdx_paths(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    (corpus / "docs").mkdir(parents=True)
    (corpus / "docs" / "a.mdx").write_text("# A\none two three\n", encoding="utf-8")
    (corpus / "docs" / "b.mdx").write_text(
        "---\ntitle: B\n---\n# B\nfour\n", encoding="utf-8"
    )
    (corpus / "docs" / "notes.txt").write_text("not a page\n", encoding="utf-8")

    chunks = chunk_corpus(corpus, chunker="header")
    summary = summarize_chunks(
        chunks, page_paths=["docs/a.mdx", "docs/b.mdx", "docs/empty.mdx"]
    )

    assert [chunk.page_path for chunk in chunks] == ["docs/a.mdx", "docs/b.mdx"]
    assert summary["chunk_count"] == 2
    assert summary["page_count"] == 2
    assert summary["pages_without_chunks"] == ["docs/empty.mdx"]
    assert summary["token_counts"] == {
        "min": 2,
        "p25": 2,
        "median": 3.0,
        "p75": 4,
        "p90": 4,
        "max": 4,
        "mean": 3.0,
    }
    assert summary["token_buckets"] == {
        "0": 0,
        "1-32": 2,
        "33-128": 0,
        "129-256": 0,
        "257-512": 0,
        "513+": 0,
    }
    assert summary["chunks_per_page"] == {"min": 0, "median": 1.0, "max": 1}


def test_build_chunk_report_covers_both_chunkers_and_evaluation_pages(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    (corpus / "docs").mkdir(parents=True)
    (corpus / "docs" / "a.mdx").write_text(
        "# A\none two three four five\n", encoding="utf-8"
    )
    (corpus / "docs" / "b.mdx").write_text("# B\nsix\n", encoding="utf-8")
    questions = tmp_path / "questions.json"
    questions.write_text(
        json.dumps(
            [
                {
                    "id": "q001",
                    "query": "Question?",
                    "language": "en",
                    "relevant_pages": ["docs/a.mdx"],
                }
            ]
        ),
        encoding="utf-8",
    )

    report = build_chunk_report(
        corpus, questions, fixed_options={"chunk_size_tokens": 2, "overlap_tokens": 0}
    )

    assert report["corpus"] == {"pages": 2}
    assert report["chunkers"]["fixed"]["config"] == {
        "chunk_size_tokens": 2,
        "overlap_tokens": 0,
        "tokenizer": TOKENIZER_ID,
    }
    assert report["chunkers"]["fixed"]["summary"]["chunk_count"] == 4
    assert report["chunkers"]["header"]["config"] == {
        "heading_levels": [1, 2, 3, 4, 5, 6],
        "include_heading_line": True,
        "tokenizer": TOKENIZER_ID,
    }
    assert report["chunkers"]["header"]["summary"]["chunk_count"] == 2
    assert report["evaluation"] == {
        "source": str(questions),
        "question_count": 1,
        "relevant_page_count": 1,
        "pages": {"docs/a.mdx": {"fixed": 3, "header": 1}},
    }

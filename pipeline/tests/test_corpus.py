import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from retrieval_stack.corpus import (
    CorpusError,
    list_mdx_files,
    read_corpus_revision,
    sync_corpus,
)


def _git(cwd: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


@pytest.fixture
def git_corpus(tmp_path: Path) -> SimpleNamespace:
    repo = tmp_path / "upstream"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test Author")
    _git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")

    (repo / "docs" / "01-app").mkdir(parents=True)
    (repo / "docs" / "01-app" / "installation.mdx").write_text(
        "# Installation v1\n", encoding="utf-8"
    )
    (repo / "docs" / "notes.txt").write_text("not documentation\n", encoding="utf-8")
    (repo / "license.md").write_text("MIT License\n", encoding="utf-8")
    (repo / "readme.md").write_text("upstream readme\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "first commit")
    first = _git(repo, "rev-parse", "HEAD")

    (repo / "docs" / "01-app" / "installation.mdx").write_text(
        "# Installation v2\n", encoding="utf-8"
    )
    (repo / "docs" / "02-pages").mkdir()
    (repo / "docs" / "02-pages" / "intro.mdx").write_text(
        "# Pages Router\n", encoding="utf-8"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "second commit")
    second = _git(repo, "rev-parse", "HEAD")

    return SimpleNamespace(repo=repo, first=first, second=second)


def test_read_corpus_revision_returns_trimmed_sha(tmp_path: Path) -> None:
    revision_file = tmp_path / "corpus-revision.txt"
    revision_file.write_text("  abcdef0123456789abcdef0123456789abcdef01\n", encoding="utf-8")

    assert (
        read_corpus_revision(revision_file)
        == "abcdef0123456789abcdef0123456789abcdef01"
    )


def test_read_corpus_revision_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(CorpusError, match="not found"):
        read_corpus_revision(tmp_path / "missing.txt")


def test_read_corpus_revision_rejects_invalid_sha(tmp_path: Path) -> None:
    revision_file = tmp_path / "corpus-revision.txt"
    revision_file.write_text("not-a-commit\n", encoding="utf-8")

    with pytest.raises(CorpusError, match="40-character"):
        read_corpus_revision(revision_file)


def test_sync_corpus_checks_out_exact_revision(
    git_corpus: SimpleNamespace, tmp_path: Path
) -> None:
    destination = tmp_path / "corpus"

    sync_corpus(str(git_corpus.repo), git_corpus.first, destination)

    assert _git(destination, "rev-parse", "HEAD") == git_corpus.first
    assert (
        destination / "docs" / "01-app" / "installation.mdx"
    ).read_text(encoding="utf-8") == "# Installation v1\n"
    assert not (destination / "docs" / "02-pages" / "intro.mdx").exists()


def test_sync_corpus_only_checks_out_docs_and_license(
    git_corpus: SimpleNamespace, tmp_path: Path
) -> None:
    destination = tmp_path / "corpus"

    sync_corpus(str(git_corpus.repo), git_corpus.second, destination)

    assert (destination / "license.md").read_text(encoding="utf-8") == "MIT License\n"
    assert (destination / "docs" / "01-app" / "installation.mdx").exists()
    assert not (destination / "readme.md").exists()


def test_sync_corpus_is_repeatable_and_restores_modified_files(
    git_corpus: SimpleNamespace, tmp_path: Path
) -> None:
    destination = tmp_path / "corpus"

    sync_corpus(str(git_corpus.repo), git_corpus.second, destination)
    (destination / "docs" / "01-app" / "installation.mdx").write_text(
        "local edit\n", encoding="utf-8"
    )
    sync_corpus(str(git_corpus.repo), git_corpus.second, destination)

    assert _git(destination, "rev-parse", "HEAD") == git_corpus.second
    assert (
        destination / "docs" / "01-app" / "installation.mdx"
    ).read_text(encoding="utf-8") == "# Installation v2\n"


def test_sync_corpus_rejects_invalid_revision(
    git_corpus: SimpleNamespace, tmp_path: Path
) -> None:
    destination = tmp_path / "corpus"

    with pytest.raises(CorpusError, match="40-character"):
        sync_corpus(str(git_corpus.repo), "deadbeef", destination)

    assert not destination.exists()


def test_sync_corpus_fails_when_revision_does_not_exist(
    git_corpus: SimpleNamespace, tmp_path: Path
) -> None:
    destination = tmp_path / "corpus"
    missing_revision = "0" * 40

    with pytest.raises(CorpusError, match="git fetch"):
        sync_corpus(str(git_corpus.repo), missing_revision, destination)

    assert not (destination / "docs" / "01-app" / "installation.mdx").exists()


def test_sync_corpus_rejects_non_git_destination(
    git_corpus: SimpleNamespace, tmp_path: Path
) -> None:
    destination = tmp_path / "corpus"
    destination.mkdir()
    (destination / "keep.txt").write_text("human file\n", encoding="utf-8")

    with pytest.raises(CorpusError, match="not a Git checkout"):
        sync_corpus(str(git_corpus.repo), git_corpus.first, destination)


def test_list_mdx_files_returns_sorted_relative_mdx_paths_only(
    git_corpus: SimpleNamespace, tmp_path: Path
) -> None:
    destination = tmp_path / "corpus"
    sync_corpus(str(git_corpus.repo), git_corpus.second, destination)

    assert list_mdx_files(destination) == [
        Path("docs/01-app/installation.mdx"),
        Path("docs/02-pages/intro.mdx"),
    ]

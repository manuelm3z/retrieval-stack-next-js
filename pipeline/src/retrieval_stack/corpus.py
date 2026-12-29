from __future__ import annotations

import re
import subprocess
from pathlib import Path

_SHA_RE = re.compile(r"[0-9a-f]{40}")

SPARSE_PATHS = ("docs", "license.md")


class CorpusError(RuntimeError):
    """Raised when the pinned corpus cannot be read or checked out."""


def read_corpus_revision(path: Path) -> str:
    path = Path(path)
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise CorpusError(f"Corpus revision file not found: {path}") from exc

    revision = raw.strip()
    if not _SHA_RE.fullmatch(revision):
        raise CorpusError(
            f"Invalid corpus revision in {path}: expected a 40-character lowercase "
            f"hexadecimal commit SHA, got {revision!r}"
        )
    return revision


def _run_git(args: list[str], cwd: Path | None = None) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        message = completed.stderr.strip() or completed.stdout.strip()
        raise CorpusError(f"git {' '.join(args)} failed: {message}")
    return completed.stdout.strip()


def sync_corpus(repo_url: str, revision: str, destination: Path) -> None:
    if not _SHA_RE.fullmatch(revision):
        raise CorpusError(
            "Invalid corpus revision: expected a 40-character lowercase hexadecimal "
            f"commit SHA, got {revision!r}"
        )

    destination = Path(destination)
    if destination.exists():
        if (destination / ".git").exists():
            pass
        elif any(destination.iterdir()):
            raise CorpusError(
                f"Destination exists and is not a Git checkout: {destination}"
            )
        else:
            _run_git(["init", "-q"], cwd=destination)
    else:
        destination.mkdir(parents=True)
        _run_git(["init", "-q"], cwd=destination)

    remotes = _run_git(["remote"], cwd=destination).splitlines()
    if "origin" in remotes:
        _run_git(["remote", "set-url", "origin", repo_url], cwd=destination)
    else:
        _run_git(["remote", "add", "origin", repo_url], cwd=destination)

    _run_git(["config", "core.sparseCheckout", "true"], cwd=destination)
    _run_git(["config", "core.sparseCheckoutCone", "false"], cwd=destination)
    sparse_file = destination / ".git" / "info" / "sparse-checkout"
    sparse_file.parent.mkdir(parents=True, exist_ok=True)
    sparse_file.write_text(
        "".join(f"/{path}/\n" if "." not in path else f"/{path}\n" for path in SPARSE_PATHS),
        encoding="utf-8",
    )

    _run_git(["fetch", "--depth", "1", "origin", revision], cwd=destination)
    _run_git(["checkout", "--detach", "--force", revision], cwd=destination)
    _run_git(["reset", "--hard", revision], cwd=destination)

    head = _run_git(["rev-parse", "HEAD"], cwd=destination)
    if head != revision:
        raise CorpusError(
            f"Corpus checkout mismatch: expected revision {revision}, got {head}"
        )


def list_mdx_files(root: Path) -> list[Path]:
    root = Path(root)
    paths = []
    for candidate in root.rglob("*.mdx"):
        if not candidate.is_file():
            continue
        relative = candidate.relative_to(root)
        if ".git" in relative.parts:
            continue
        paths.append(relative)
    return sorted(paths)

from __future__ import annotations

import json
from pathlib import Path

from retrieval_stack.parity import build_parity_fixture


def test_committed_parity_fixture_matches_generator() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    fixture_path = repo_root / "web" / "src" / "lib" / "fixtures" / "parity.json"
    assert fixture_path.is_file(), "run `uv run python -m retrieval_stack.parity`"
    committed = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert committed == build_parity_fixture()

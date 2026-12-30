#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root/pipeline"

echo "==> Validating data/questions/questions.json"
uv run python - <<'PY'
import sys
from pathlib import Path

from retrieval_stack.questions import load_questions

root = Path("..").resolve()
questions = load_questions(
    root / "data/questions/questions.json",
    root / "data/corpus",
)
by_language = {}
for question in questions:
    by_language[question.language] = by_language.get(question.language, 0) + 1
summary = ", ".join(f"{lang}: {count}" for lang, count in sorted(by_language.items()))
print(f"{len(questions)} questions valid ({summary})")
if not 30 <= len(questions) <= 50:
    print(
        "warning: expected 30-50 questions for the final evaluation set",
        file=sys.stderr,
    )
PY

echo "==> Evaluating all retrieval variants"
uv run python -m retrieval_stack.evaluate \
  --chunker fixed \
  --source-top-k 20 \
  --top-k 10 \
  --rerank-candidates 20 \
  --repeats 5 \
  --warmup 1 \
  --output ../data/evaluation/metrics.json

echo "==> Exporting browser artifacts"
uv run python -m retrieval_stack.export \
  --output ../web/public/artifacts

echo "==> Verifying exported artifacts"
uv run python - <<'PY'
import json
from pathlib import Path

from retrieval_stack.export import load_artifacts

root = Path("..").resolve()
bundle = load_artifacts(root / "web/public/artifacts")
metrics = json.loads(
    (root / "data/evaluation/metrics.json").read_text(encoding="utf-8")
)
print(f"metrics: {metrics['questions']['count']} questions")
for name, variants in metrics["variants"].items():
    overall = variants["metrics"]["overall"]
    print(
        f"{name}: recall@5 {overall['recall@5']:.3f}, "
        f"MRR {overall['mrr']:.3f}, "
        f"median latency {variants['latency_ms']['median_ms']:.3f} ms"
    )
print(f"artifacts: {len(bundle['manifest']['files'])} files verified")
PY

echo
echo "Done. Update the results tables in docs/evaluation.md"
echo "(and docs/bm25.md, docs/chunking.md, docs/hybrid-search.md, docs/reranking.md)."

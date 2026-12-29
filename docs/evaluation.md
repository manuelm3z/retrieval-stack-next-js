# Evaluation questions

The evaluation set is a hand-authored test oracle: 30-50 natural questions
written by the project owner, each labelled with one or more relevant pages
from the pinned Next.js documentation corpus. The labels are human judgment,
not generated or inferred by a model.

## Files

- `data/questions/schema.json`: JSON Schema for the question list.
- `data/questions/questions.example.json`: two illustrative records showing the
  format; do not count it as the evaluation set.
- `data/questions/questions.json`: the owner-authored evaluation set (30-50
  records). Create it by copying the example file and replacing the examples.
- `pipeline/src/retrieval_stack/questions.py`: loader and validator.
- `pipeline/tests/test_questions.py`: valid and invalid case tests.

## Record format

The file is a JSON array. Each record has exactly these fields:

| Field | Type | Rules |
| --- | --- | --- |
| `id` | string | Non-empty and unique across the file, for example `q001` |
| `query` | string | Non-empty question text in English or Spanish |
| `language` | string | Exactly `"en"` or `"es"` |
| `relevant_pages` | array of strings | At least one unique, non-empty repository-relative `.mdx` path that exists in the checked-out corpus, for example `docs/01-app/01-getting-started/01-installation.mdx` |

Paths are relative to the corpus root `data/corpus/`, matching the paths
returned by `list_mdx_files`. Absolute paths, paths containing `..`, duplicate
page paths within a record, non-MDX files, and pages missing from the pinned
checkout are rejected. Validation errors name the record (index and id when
available) and the invalid field.

## How to write the evaluation set

1. Make sure the pinned corpus is checked out as described in
   `docs/corpus.md`.
2. Copy `data/questions/questions.example.json` to
   `data/questions/questions.json`.
3. Write 30-50 questions in your own words, mixing English and Spanish. Ask
   the kinds of questions a developer would bring to the Next.js docs.
4. Use each question's `language` to mark the query language, not the language
   of the retrieved documentation (the source docs stay in English).
5. Mark every page that genuinely answers the question in `relevant_pages`.
   Multiple pages are allowed and use the same repository-relative path
   convention. Do not add pages that would not help a reader.
6. Keep IDs unique. Reusing a sequential scheme such as `q001` through `q040`
   makes review easier.
7. Do not generate questions or labels automatically. The owner writes the
   questions and annotations by hand.

Useful commands for finding candidate pages and their exact paths:

```sh
find data/corpus/docs -name '*.mdx' | sort
rg -l "your topic" data/corpus/docs
```

## Validate the dataset

From `pipeline/`, validate the file against the pinned corpus and confirm the
dataset size:

```sh
uv run python -c "from pathlib import Path; from retrieval_stack.questions import load_questions; root = Path('..').resolve(); questions = load_questions(root / 'data/questions/questions.json', root / 'data/corpus'); print(f'{len(questions)} questions valid'); assert 30 <= len(questions) <= 50, 'expected 30-50 questions'"
```

Run the pipeline tests:

```sh
uv run pytest -q
```

The loader checks IDs, query text, language, unique relevant pages, safe paths,
file existence, and `.mdx` suffixes. It does not judge whether a label is
semantically correct; that remains the owner's review responsibility.

## Metric convention reminder

Later retrieval evaluation converts chunk rankings to unique page paths before
computing page-level metrics. A question counts as a hit when any of its
annotated relevant pages is retrieved, and each relevant page is counted once
even if it produced multiple chunks.

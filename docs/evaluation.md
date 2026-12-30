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

## Metric convention

Retrieval evaluation converts chunk rankings to unique page paths before
computing page-level metrics. A question counts as a hit when any of its
annotated relevant pages is retrieved, and each relevant page is counted once
even if it produced multiple chunks.

## Metrics and ablations

`pipeline/src/retrieval_stack/metrics.py` implements page-level metrics and
latency summaries:

```python
collapse_pages(ranked_chunks) -> list[str]
recall_at_k(ranked_pages, relevant_pages, k) -> float
reciprocal_rank(ranked_pages, relevant_pages) -> float
score_ranking(ranked_pages, relevant_pages, k_values=(1, 5, 10)) -> dict
aggregate_metrics(records, k_values=(1, 5, 10)) -> dict
latency_summary(samples_ms) -> dict
```

- `collapse_pages` keeps the first occurrence of each page path in a
  `ScoredChunk` ranking, so a page with several retrieved chunks occupies one
  position.
- `recall_at_k` is the fraction of unique relevant pages that appear in the
  first `k` unique ranked pages: `found / len(unique relevant pages)`. It is a
  set-coverage test: one question can score between 0 and 1 when it has several
  relevant pages. Duplicate ranked pages count once at their first position;
  duplicate relevant pages count once in the denominator. `k = 0` and empty
  rankings return `0.0`.
- `reciprocal_rank` is `1 / rank` of the first relevant page in the unique
  ranking (1-based), or `0.0` when no relevant page is retrieved. It measures
  the position of the first useful result.
- `score_ranking` returns `recall@1`, `recall@5`, `recall@10` and `mrr` for one
  question. `aggregate_metrics` averages those values overall and per query
  language (`overall`, plus each language present, sorted), and includes the
  question count per group.
- `latency_summary` returns `runs`, `median_ms`, `p95_ms`, `min_ms` and
  `max_ms`. `p95_ms` uses the nearest-rank method: the smallest observed sample
  with at least 95% of samples at or below it.
- Invalid inputs raise `TypeError` or `ValueError`: non-integer or negative
  `k`, empty `relevant_pages`, non-string page paths, unknown language labels,
  empty records or samples, non-finite or negative latency samples.

## Evaluation command

`pipeline/src/retrieval_stack/evaluate.py` runs all four variants on the same
chunk snapshot (one `chunk_corpus` call, one BM25 index, one dense index, one
question load):

| Variant | Retrieval |
| --- | --- |
| `bm25` | `BM25Index.search(query, top_k)` |
| `dense` | query embedding (`query: ` prefix, cache disabled) + `DenseIndex.search(..., top_k)` |
| `rrf` | BM25 top `source_top_k` + dense top `source_top_k`, fused with `k = 60`, truncated to `top_k` |
| `rrf_rerank` | RRF top `rerank_candidates`, then `rerank(query, candidates, model, top_n=top_k)` |

Reproduce from `pipeline/`:

```sh
uv run python -m retrieval_stack.evaluate \
  --chunker fixed \
  --source-top-k 20 \
  --top-k 10 \
  --rerank-candidates 20 \
  --repeats 5 \
  --warmup 1 \
  --output ../data/evaluation/metrics.json
```

## Refresh after editing the questions

From the repository root, run the one-shot refresh script after editing
`data/questions/questions.json`:

```sh
pnpm run eval:refresh
```

It validates the question file against the pinned corpus (warns if the count is
outside 30-50), re-runs all four variants and writes
`data/evaluation/metrics.json`, re-exports and verifies
`web/public/artifacts/` (including the new manifest hashes), and prints an
overall metric summary. It reminds you to update the results tables in the
documentation; those are not rewritten automatically.

The script lives at `scripts/refresh-evaluation.sh`; you can also invoke it
directly with `./scripts/refresh-evaluation.sh` or via `npm run eval:refresh`.

The default embedding cache is `pipeline/.cache/embeddings/` (ignored by Git).
The JSON report (`schema_version: 1`) records:

- corpus revision (from `data/corpus-revision.txt` when present), chunk and
  page counts;
- question path, count and count by language;
- chunker and chunker config, BM25 `k1`/`b`/tokenizer, dense model ID,
  revision and dimensions, RRF `k` and `source_top_k`, reranker model ID,
  revision, max sequence length, candidate window and `top_n`;
- evaluation variants, `top_k` and recall cutoffs;
- latency protocol, scope and measured cold model-load times;
- hardware (platform, machine, CPU count, Python version) and package
  versions;
- per variant: aggregate metrics (`overall`, `en`, `es`), latency summary and
  per-question ranked page lists with their metrics.

## Latency protocol

- Models are loaded once before any query is timed. Cold model-load time is
  measured separately with `time.perf_counter` and stored under
  `latency_protocol.model_load_ms`; it is excluded from query latency.
- For each variant and each question, `warmup` unmeasured runs run first,
  followed by `repeats` measured runs.
- Query latency includes all retrieval work for the variant: BM25 search,
  dense query encoding and cosine search, RRF fusion, and cross-encoder
  reranking for `rrf_rerank`. The query embedding cache is disabled
  (`cache=False`) so the dense query encode is always performed.
- `latency_ms` aggregates every measured run of every question in the variant
  (for example, 2 questions x 5 repeats = 10 runs) with median and
  nearest-rank p95.
- All numbers are **Python offline CPU measurements**
  (`latency_protocol.scope = "python_offline_cpu"`), not browser measurements.
  The web demo labels these values as Python offline CPU measurements and has
  not measured browser model load or query latency yet.

## Results on the current question file

Measured on 2026-12-29 with the pinned corpus
(`038bada18562e9fbc3485306c97cfda058c8496e`, 3,919 fixed chunks across 478
pages), `data/questions/questions.json` (**2 illustrative questions only**:
q001 es, q002 en), `source_top_k = 20`, `top_k = 10`,
`rerank_candidates = 20`, RRF `k = 60`, 1 warm-up and 5 measured runs per
question. Hardware: Apple M4 Pro, 24 GiB RAM, macOS 27.3.1, CPU; Python
3.12.16, `sentence-transformers 6.3.0`, `transformers 5.27.1`,
`torch 2.16.0`, `numpy 2.6.0`. Exact values are in
`data/evaluation/metrics.json`.

| Variant | Group | Questions | recall@1 | recall@5 | recall@10 | MRR | Median latency (ms) | p95 latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | overall | 2 | 0.417 | 0.750 | 0.750 | 1.000 | 3.256 | 4.074 |
| BM25 | en | 1 | 0.500 | 0.500 | 0.500 | 1.000 | | |
| BM25 | es | 1 | 0.333 | 1.000 | 1.000 | 1.000 | | |
| Dense | overall | 2 | 0.417 | 0.583 | 1.000 | 1.000 | 9.331 | 9.931 |
| Dense | en | 1 | 0.500 | 0.500 | 1.000 | 1.000 | | |
| Dense | es | 1 | 0.333 | 0.667 | 1.000 | 1.000 | | |
| RRF | overall | 2 | 0.417 | 1.000 | 1.000 | 1.000 | 11.823 | 12.397 |
| RRF | en | 1 | 0.500 | 1.000 | 1.000 | 1.000 | | |
| RRF | es | 1 | 0.333 | 1.000 | 1.000 | 1.000 | | |
| RRF + reranker | overall | 2 | 0.417 | 0.583 | 0.750 | 1.000 | 403.904 | 607.281 |
| RRF + reranker | en | 1 | 0.500 | 0.500 | 0.500 | 1.000 | | |
| RRF + reranker | es | 1 | 0.333 | 0.667 | 1.000 | 1.000 | | |

Cold model load (excluded from query latency): dense encoder 3,538 ms,
reranker 1,095 ms.

Observations and limits:

- The question file still has only two illustrative questions, so these
  numbers demonstrate that the metric and latency pipeline works end to end.
  They are **not** a final ranking claim and cannot select a default UI
  configuration. The owner's 30-50 hand-written questions (Phase 0 item still
  open) must exist before choosing defaults.
- RRF improves recall@5 over both single-source variants on this tiny sample,
  and the reranker costs roughly 35-55x more query time than RRF (about
  0.40 s median versus 0.012 s) because it scores 20 query/passage pairs with
  a 141M-parameter cross-encoder.
- The reranker slightly lowers recall@5/@10 here: rescoring reorders the
  candidate window and its `top_n = 10` chunks can cover fewer distinct pages
  than the RRF top 10 chunks. With two questions this gap is noise; the
  ablation will be meaningful only with the full question set.
- Latency varies between runs; metrics and rankings do not. Running the
  command twice against the same corpus, cache and question file produced
  identical aggregate metrics and identical per-question ranked page lists
  for all four variants (checked automatically).

## Tests

`pipeline/tests/test_metrics.py` covers perfect, partial, missed,
duplicate-chunk, duplicate-relevant-page, cutoff (`k = 0`, `k` beyond the
ranking), empty-result and validation cases with hand-computed values, plus
overall/en/es aggregation and median/p95 latency summaries.

`pipeline/tests/test_evaluate.py` covers the report structure and policy
validation with fake encoder and scorer objects (no network), and verifies
that two runs give equal metrics and rankings and that the reranker scorer
changes the reranked ordering.

Run from `pipeline/`:

```sh
uv run pytest -q
```

Expected: all tests pass (127 at the end of Phase 6).

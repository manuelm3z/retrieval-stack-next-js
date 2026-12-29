# RRF hybrid retrieval

Phase 4 combines the BM25 and dense rankings with Reciprocal Rank Fusion
(RRF). It uses only the rank positions of each source, so BM25 scores and
cosine similarities never need to be compared on a shared scale.

## Algorithm

`pipeline/src/retrieval_stack/fusion.py` exposes:

```python
rrf(rankings, k=60, top_k=20) -> list[ScoredChunk]
```

- Each inner iterable is one ranked list of `ScoredChunk` records, ordered
  best first.
- Upstream scores are ignored; RRF uses only 1-based ranks.
- Repeated `chunk_id` values inside one source list are deduplicated,
  keeping the first (best) occurrence. A chunk that appears in both lists
  accumulates one contribution from each list.
- Each occurrence contributes `1 / (k + rank)`. The fused score is the sum
  over sources where the chunk appears.
- Results are sorted by fused score descending. Equal scores break ties
  deterministically by `chunk_id` ascending, so input order never changes
  the result.
- `k` must be a finite number `>= 0` (default `60`); `top_k` must be a
  non-negative integer (default `20`). `top_k = 0`, empty rankings and empty
  source lists return `[]`.
- Entries must be `ScoredChunk` records; invalid inputs raise `TypeError` or
  `ValueError`.

`rrf_trace(rankings, source_names=(...), k=60, top_k=20)` returns the same
ordering as JSON-ready records with `rank`, `chunk_id`, `page_path`,
`heading_path`, `fused_score` and a `source_ranks` mapping
(`{"bm25": rank_or_none, "dense": rank_or_none}`).

## Sample trace

The sample was generated on 2026-12-29 with the pinned corpus
(`038bada18562e9fbc3485306c97cfda058c8496e`, 3,919 fixed chunks across 478
pages), `data/questions/questions.json` (two illustrative questions currently
in the repo), the pinned `intfloat/multilingual-e5-small` revision
`614241f622f53c4eeff9890bdc4f31cfecc418b3`, `source_top_k = 20`,
`k = 60`, `top_k = 20` and weights loaded from the local Hugging Face cache.

Reproduce from `pipeline/`:

```sh
uv run python -m retrieval_stack.fusion \
  --chunker fixed \
  --source-top-k 20 \
  --top-k 20
```

The default embedding cache is `pipeline/.cache/embeddings/` (ignored by
Git). The full command prints the JSON report with 20 fused entries per
question; the tables below show the first 10.

### q001 (es): ¿What is Next.js y qué ventajas ofrece frente a React con Vite?

Relevant pages: `docs/01-app/02-guides/single-page-applications.mdx`,
`docs/01-app/02-guides/migrating/from-vite.mdx`,
`docs/01-app/02-guides/testing/vitest.mdx`.

| Rank | Chunk ID | BM25 rank | Dense rank | Fused score | Relevant page? |
| ---: | --- | ---: | ---: | ---: | :---: |
| 1 | `docs/01-app/02-guides/migrating/from-vite.mdx::fixed::0000` | 3 | 2 | 0.032002 | yes |
| 2 | `docs/01-app/02-guides/single-page-applications.mdx::fixed::0025` | 9 | 1 | 0.030886 | yes |
| 3 | `docs/01-app/02-guides/single-page-applications.mdx::fixed::0026` | 4 | 6 | 0.030777 | yes |
| 4 | `docs/01-app/02-guides/migrating/from-vite.mdx::fixed::0024` | 1 | 14 | 0.029907 | yes |
| 5 | `docs/01-app/02-guides/single-page-applications.mdx::fixed::0015` | 12 | 13 | 0.027588 | yes |
| 6 | `docs/01-app/02-guides/testing/vitest.mdx::fixed::0004` | 2 | — | 0.016129 | yes |
| 7 | `docs/01-app/04-glossary.mdx::fixed::0003` | — | 3 | 0.015873 | no |
| 8 | `docs/01-app/01-getting-started/04-linking-and-navigating.mdx::fixed::0007` | — | 4 | 0.015625 | no |
| 9 | `docs/01-app/02-guides/migrating/from-vite.mdx::fixed::0021` | 5 | — | 0.015385 | yes |
| 10 | `docs/01-app/02-guides/upgrading/version-16.mdx::fixed::0037` | — | 5 | 0.015385 | no |

### q002 (en): What is the difference between App Router and Pages Router?

Relevant pages: `docs/index.mdx`, `docs/01-app/index.mdx`.

| Rank | Chunk ID | BM25 rank | Dense rank | Fused score | Relevant page? |
| ---: | --- | ---: | ---: | ---: | :---: |
| 1 | `docs/index.mdx::fixed::0001` | 1 | 6 | 0.031545 | yes |
| 2 | `docs/01-app/03-api-reference/02-components/index.mdx::fixed::0000` | 3 | 10 | 0.030159 | no |
| 3 | `docs/01-app/03-api-reference/04-functions/index.mdx::fixed::0000` | 4 | 11 | 0.029710 | no |
| 4 | `docs/02-pages/04-api-reference/04-config/01-next-config-js/crossOrigin.mdx::fixed::0000` | 5 | 12 | 0.029274 | no |
| 5 | `docs/01-app/index.mdx::fixed::0000` | — | 1 | 0.016393 | yes |
| 6 | `docs/01-app/02-guides/css-in-js.mdx::fixed::0000` | 2 | — | 0.016129 | no |
| 7 | `docs/02-pages/03-building-your-application/01-routing/index.mdx::fixed::0000` | — | 2 | 0.016129 | no |
| 8 | `docs/02-pages/index.mdx::fixed::0000` | — | 3 | 0.015873 | no |
| 9 | `docs/04-community/01-contribution-guide.mdx::fixed::0008` | — | 4 | 0.015625 | no |
| 10 | `docs/01-app/03-api-reference/05-config/01-next-config-js/rewrites.mdx::fixed::0000` | — | 5 | 0.015385 | no |

Observations from the trace:

- Chunks found by both sources outrank chunks found by only one source:
  agreement across two ranks yields roughly `2 / 61` while a single source
  yields at most `1 / 61`.
- For `q001`, all five top fused chunks are relevant pages, even though the
  dense and BM25 ranks disagree; dense lifts pages that BM25 ranks low, and
  consensus lifts chunks present in both lists.
- For `q002`, RRF advances `docs/01-app/index.mdx` to rank 5 through its dense
  rank 1 even though BM25 did not return it in the top 20. This shows the
  fused list is not just a copy of either source list.
- Ties are visible in `q001` ranks 9-10 and `q002` ranks 6-7/9-10; their order
  follows the `chunk_id` ascending tie-break rule.
- These are illustrative traces, not final metric claims. Phase 6 computes
  recall@k, MRR and latency for all four variants after the full evaluation
  set exists.

## Hybrid report

`build_hybrid_report(corpus_root, questions_path, cache_dir=..., ...)` builds
one BM25 index and one dense index over the same chunks, queries both with
`source_top_k = 20`, fuses them with `rrf`, and attaches per-question trace
entries (`source_ranks`, `fused_score`, relevant flag and snippet). The CLI
above writes this JSON report; `--output <path>` writes it to a file instead
of stdout. `--chunker header` selects the heading-aware chunker; BM25 `k1`/`b`,
chunk size/overlap, `--rrf-k`, `--source-top-k` and `--top-k` are
configurable. Dense model identifiers and dimensions are recorded in the
report.

## Tests

`pipeline/tests/test_fusion.py` covers:

- agreement between identical rankings and summing reciprocal ranks;
- disagreement with hand-computed fused scores and ordering;
- a document present in only one source list;
- duplicate `chunk_id` values inside a source and across sources;
- deterministic tie-breaking by `chunk_id`;
- empty inputs, `top_k = 0`, truncation and invalid parameters/entries;
- trace source ranks and fused score;
- an end-to-end hybrid report with a fake encoder (no network).

Run from `pipeline/`:

```sh
uv run pytest -q
```

Expected: all tests pass (101 at the end of Phase 4).

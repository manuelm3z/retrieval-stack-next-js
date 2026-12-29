# MDX chunking experiment

This phase compares two deterministic chunkers over the pinned Next.js corpus
(`data/corpus`, commit `038bada18562e9fbc3485306c97cfda058c8496e`). Both
produce the same `Chunk` record shape so later retrieval and evaluation can
select either mode without changing the rest of the pipeline.

## Shared chunk record

Defined in `pipeline/src/retrieval_stack/chunks.py` and validated by
`validate_chunk_record` / `Chunk.from_dict`:

| Field | Type | Meaning |
| --- | --- | --- |
| `chunk_id` | string | Stable deterministic ID: `{page_path}::{chunker}::{ordinal:04d}` |
| `page_path` | string | Repository-relative MDX path, for example `docs/01-app/01-getting-started/01-installation.mdx` |
| `heading_path` | list of strings | Active heading ancestry for the chunk |
| `text` | string | Chunk text without surrounding whitespace |
| `start_offset` | integer | 0-based inclusive offset into the original MDX source |
| `end_offset` | integer | 0-based exclusive offset into the original MDX source |
| `chunker` | string | `"fixed"` or `"header"` |
| `config` | object | Chunker parameters, including the tokenizer ID |

Invariants enforced by the validator and tests:

- Records have exactly the fields above; no unknown or missing fields.
- `text` is non-empty after trimming.
- `0 <= start_offset < end_offset` and `end_offset - start_offset == len(text)`.
- For every generated chunk, `source[start_offset:end_offset] == text`; offsets
  always point into the original file, including its frontmatter.
- `chunk_id` is unique within a page/chunker run and deterministic across runs.

## Deterministic tokenizer and normalizer

Both chunkers use the same tokenizer (`TOKENIZER_ID = "nfkc-lower-alnum"`),
implemented in `pipeline/src/retrieval_stack/tokenize.py` and shared with BM25
in Phase 2 (`chunks.py` re-exports it for the chunking API):

1. A token is a maximal run of Unicode alphanumeric code points in the source
   text (`str.isalnum()` in Python: Unicode letter and number categories).
   Combining marks immediately following a token stay inside that token.
2. Everything else (whitespace, punctuation, symbols, underscore) separates
   tokens. `¿`, `¡`, `.`, `-`, and similar characters are never part of a token.
3. The token value is Unicode NFKC normalized and lowercased. Accents are kept:
   `¡Cómo funciona el cacheo!` becomes `["cómo", "funciona", "el", "cacheo"]`.

Offsets are computed against the original text before normalization so chunk
boundaries remain valid source slices. The TypeScript port in Phase 7 must
reproduce the same rules (NFKC + lowercase, Unicode letter/number runs,
combining marks included after the first token character).

## Shared parsing rules

- **Frontmatter:** if the file begins with a `---` line closed by another `---`
  line, everything up to and including the closing line is skipped. Offsets
  still refer to the full file. An unclosed opening `---` is treated as body
  text. Frontmatter-only pages produce no chunks.
- **Headings:** ATX headings (1-6 `#`, up to three leading spaces, required
  space after the hashes) are parsed outside fenced code blocks. Backtick and
  tilde fences of three or more characters are tracked. Optional closing hashes
  are stripped from titles. Heading ancestry pops by level, so an `H3` after an
  `H2` is nested under it, and a following `H2` becomes a sibling.
- **Empty input:** empty, whitespace-only, and frontmatter-only pages return an
  empty chunk list.

## Chunkers

### Fixed-size token windows (`chunk_fixed`)

- Defaults: `chunk_size_tokens = 160`, `overlap_tokens = 32`.
- Tokenizes the body (after frontmatter) and creates windows of at most
  `chunk_size_tokens` tokens. The next window starts at
  `current_start + (chunk_size_tokens - overlap_tokens)`.
- The final window ends at the last body token; every token is covered.
- `text` spans from the first token start to the last token end of the window,
  preserving original markdown/punctuation between tokens.
- `heading_path` is the active heading ancestry at the chunk's start offset.
  It is metadata only: window boundaries ignore headings, so a chunk can span
  multiple sections or cut a code block.
- `config`: `{"chunk_size_tokens": ..., "overlap_tokens": ..., "tokenizer": "nfkc-lower-alnum"}`.
- Validation rejects non-positive chunk size, negative overlap, and overlap
  greater than or equal to chunk size.

### Heading-aware sections (`chunk_header`)

- Splits the body at every ATX heading (levels 1-6).
- Each chunk contains the heading line plus its body up to the next heading of
  any level; surrounding whitespace is trimmed. Content before the first
  heading becomes a preamble chunk with `heading_path = []`.
- `heading_path` includes the current heading and all ancestors, for example
  `["Guide", "Setup", "Environment"]`.
- There is no overlap; sections partition the body without duplicating text.
- `config`: `{"heading_levels": [1, 2, 3, 4, 5, 6], "include_heading_line": true, "tokenizer": "nfkc-lower-alnum"}`.
- Heading-only sections produce small chunks containing just the heading line;
  nested content remains covered by its own chunks and heading ancestry.

Both modes are selectable through `chunk_page(page_path, text, chunker=...)`
and `chunk_corpus(corpus_root, chunker=...)`; unknown chunkers raise
`ValueError`. The comparison CLI runs both.

## Corpus report

Reproduce from `pipeline/`:

```sh
uv run python -m retrieval_stack.chunkers
# optional flags: --corpus PATH --questions PATH --chunk-size N --overlap N
```

The CLI defaults to `data/questions/questions.json` when present and otherwise
falls back to `data/questions/questions.example.json`; the `evaluation.source`
field records which file was used. The report below was generated with the
example question file because the owner-authored 30-50 question set is still
pending from Phase 0.

### Corpus totals (492 MDX pages at the pinned SHA)

Both chunkers produced chunks for 478 pages; 14 pages are frontmatter-only and
yield no chunks. Those paths are listed under `pages_without_chunks` in the
JSON report.

| Metric | Fixed (160/32) | Header |
| --- | ---: | ---: |
| Chunks | 3,919 | 3,663 |
| Pages with chunks | 478 | 478 |
| Tokens min | 13 | 1 |
| Tokens p25 | 160 | 48 |
| Tokens median | 160 | 96 |
| Tokens p75 | 160 | 176 |
| Tokens p90 | 160 | 283 |
| Tokens max | 160 | 1,404 |
| Tokens mean | 151.05 | 131.55 |
| Chunks per page min / median / max | 0 / 4.0 / 63 | 0 / 4.0 / 80 |

Token-count buckets:

| Bucket | Fixed | Header |
| --- | ---: | ---: |
| 0 | 0 | 0 |
| 1-32 | 3 | 608 |
| 33-128 | 384 | 1,662 |
| 129-256 | 3,532 | 931 |
| 257-512 | 0 | 398 |
| 513+ | 0 | 64 |

### Evaluation example pages (2 questions, 3 relevant pages)

| Page | Fixed chunks | Header chunks |
| --- | ---: | ---: |
| `docs/01-app/01-getting-started/01-installation.mdx` | 20 | 17 |
| `docs/01-app/01-getting-started/08-caching.mdx` | 37 | 18 |
| `docs/01-app/02-guides/caching-without-cache-components.mdx` | 18 | 17 |

## Observed tradeoffs

- **Fixed windows** give uniform, bounded chunk sizes (every non-tail chunk is
  exactly 160 tokens) and guarantee overlap between neighbors, which helps if a
  passage crosses a boundary. The cost is mainly semantic: boundaries ignore
  headings and markdown structure, so a chunk can start mid-sentence, mix two
  sections, or split a code sample. `heading_path` is only a hint about the
  section active at the chunk start.
- **Header sections** preserve section meaning and ancestry, which should make
  retrieval results easier to explain and link back to a heading. The cost is
  uneven granularity: many very small chunks (608 at 32 tokens or fewer, mostly
  short/heading-only sections) and a long tail (398 chunks over 256 tokens,
  64 over 512, max 1,404). The longest sections may need truncation or a
  secondary split when choosing an embedding model in Phase 3, and the very
  small chunks may add noise. There is no overlap, so answers split across a
  section boundary rely on adjacent chunks being retrieved together.
- 14 frontmatter-only pages have no searchable body in either mode; that is a
  property of the corpus, not a chunker bug.
- Both chunkers are deterministic and share the same record validator, so
  Phase 2+ retrieval/evaluation can compare the two configurations on identical
  questions without schema or ID changes.

## Tests

`pipeline/tests/test_chunkers.py` covers empty and frontmatter-only pages, a
single short page, nested headings, heading level jumps, fenced code blocks,
frontmatter skipping, long overlapping windows, invalid window configuration,
stable IDs, valid offsets/source slices, record schema round-trips, mode
selection, corpus path collection, and report summaries. Run from `pipeline/`:

```sh
uv run pytest -q
```

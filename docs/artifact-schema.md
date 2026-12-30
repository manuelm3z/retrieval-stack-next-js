# Browser artifact schema

The Python offline pipeline output as static JSON files under
`web/public/artifacts/`. The Vite build copies them to `dist/artifacts/`; no
model computation or backend is needed to serve them. Attribution and the MIT
license notice are shown in the app for every chunk excerpt.

All artifact files use `schema_version: 1`. The Python exporter writes them
with deterministic ordering; the Python loader verifies each file's byte size
and SHA-256 hash. The browser loader validates the schema version, required
metadata and dense vector length before it builds the indexes.

## Generate and verify

From `pipeline/`:

```sh
uv run python -m retrieval_stack.export --output ../web/public/artifacts
```

The exporter uses `data/corpus/` (the pinned checkout), the embedding cache in
`pipeline/.cache/embeddings/`, and `data/evaluation/metrics.json`. It prints a
summary with each file's size and hash. Load and verify offline in Python:

```python
from retrieval_stack.export import load_artifacts

bundle = load_artifacts("web/public/artifacts")
```

`load_artifacts` raises `ArtifactError` on a missing file, a byte-size or hash
mismatch, a schema version mismatch, or dense vectors that do not match the
chunk count. `load_manifest` performs the same checks and returns only the
manifest.

## `manifest.json`

Required top-level fields:

| Field | Contents |
| --- | --- |
| `schema_version` | `1` |
| `artifact_schema` | `"retrieval-stack-artifacts"` |
| `corpus` | Pinned `revision` (or `null`), `chunks`, `pages` |
| `chunker` | Chunker name, for example `"fixed"` |
| `chunker_config` | Chunker options, for example `chunk_size_tokens` and `overlap_tokens` |
| `bm25` | `k1`, `b`, `tokenizer` |
| `dense` | Python `model_id`, `revision`, `dimensions`; browser `browser_model_id`, `browser_model_revision`, `browser_dtype`; `vectors_file` |
| `rrf` | `k`, `source_top_k` |
| `reranker` | `model_id`, `revision`, `browser_dtype`, `max_sequence_length`, `candidates`, `top_n` |
| `evaluation` | `variants`, `top_k`, `recall_k_values`, `metrics_file` |
| `files` | Sorted list of `{path, bytes, sha256}` for every file below |

The manifest does not list itself in `files`.

## `chunks.json`

```json
{
  "schema_version": 1,
  "chunks": [
    {
      "chunk_id": "docs/index.mdx::fixed::0000",
      "page_path": "docs/index.mdx",
      "heading_path": ["..."],
      "text": "..."
    }
  ]
}
```

Chunks keep the corpus order (sorted MDX pages, then chunk ordinal). Offsets
and chunker config are omitted because the browser only needs identity, page
link, heading breadcrumbs and text. Source pages are linked to
`https://github.com/vercel/next.js/blob/<revision>/<page_path>`.

## `bm25.json`

```json
{
  "schema_version": 1,
  "tokenizer": "nfkc-lower-alnum",
  "k1": 1.5,
  "b": 0.75,
  "doc_count": 3919,
  "avg_doc_length": 0.0,
  "doc_lengths": [0],
  "chunks": [{"chunk_id": "...", "page_path": "..."}],
  "postings": {"term": [[0, 2]]}
}
```

- `doc_index` refers to the position in `chunks.json`.
- `postings[term]` is a list of `[doc_index, term_frequency]` pairs sorted by
  `doc_index`; terms are sorted.
- `docs/chunks.json` and `bm25.json` must describe the same chunk count; the
  browser loader rejects a mismatch.

## `dense.json`

```json
{
  "schema_version": 1,
  "model_id": "intfloat/multilingual-e5-small",
  "revision": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
  "dimensions": 384,
  "browser_model_id": "Xenova/multilingual-e5-small",
  "browser_model_revision": "761b726dd34fb83930e26aab4e9ac3899aa1fa78",
  "browser_dtype": "q8",
  "query_prefix": "query: ",
  "dtype": "float32",
  "encoding": "base64-le",
  "count": 3919,
  "vectors": "<base64>"
}
```

`vectors` is the base64 encoding of `count * dimensions` little-endian
`float32` values, row-major, already L2-normalized by `DenseIndex`. Query
vectors are computed in the browser with `transformers.js` using the pinned
`Xenova/multilingual-e5-small` revision and `query: ` prefix (NFKC whitespace
normalization), then ranked with the same cosine and tie-breaking rules as
Python.

## `metrics.json`

A byte-for-byte copy of `data/evaluation/metrics.json`
(`schema_version: 1`, `pipeline: "python_offline_cpu"`), including variant
metrics (`overall`, `en`, `es`), latency summaries, latency protocol, hardware
and model identifiers. The UI labels these values as Python offline CPU
measurements and shows cold model-load times separately from query latency.

## `models.json`

Browser runtime model configuration:

```json
{
  "schema_version": 1,
  "dense": {
    "model_id": "Xenova/multilingual-e5-small",
    "revision": "761b726dd34fb83930e26aab4e9ac3899aa1fa78",
    "dtype": "q8",
    "query_prefix": "query: "
  },
  "reranker": {
    "model_id": "Horizon-Labs/multilingual-reranker-small",
    "revision": "71cee4be46041e0d204350b57189e5903fe735e1",
    "dtype": "q8",
    "onnx_file": "onnx/model_quantized.onnx",
    "max_sequence_length": 512,
    "candidates": 20,
    "top_n": 10
  },
  "evaluation": {
    "scope": "python_offline_cpu",
    "model_load_ms": {"dense_encoder_ms": 3537.9551, "reranker_ms": 1094.6231}
  }
}
```

Model weights are downloaded by the browser from the Hugging Face CDN on
first use. The ONNX runtime wasm and loader files are loaded from the jsDelivr
CDN by `transformers.js`; the build excludes the 28 MiB local wasm copy so no
single static asset exceeds the Cloudflare Pages Free 25 MiB limit.

## Parity fixture

`web/src/lib/fixtures/parity.json` is generated by Python and committed for the
Vitest parity suite:

```sh
uv run python -m retrieval_stack.parity
```

It contains shared tokenizer cases (punctuation, Spanish accents, NFKC
ligatures, combining marks, emoji, empty text), BM25 rankings and exact scores
(including deterministic ties and empty queries), RRF fused rankings (with
duplicates and ties), and dense top-k results with a documented `1e-6` score
tolerance. `pipeline/tests/test_parity.py` checks that the committed file
matches the current Python generator.

## Current exported sizes

Generated on 2026-12-29 for the pinned corpus
(`038bada18562e9fbc3485306c97cfda058c8496e`, 3,919 fixed chunks / 478 pages):

| File | Bytes |
| --- | ---: |
| `bm25.json` | 3,566,505 |
| `chunks.json` | 5,450,691 |
| `dense.json` | 8,026,478 |
| `metrics.json` | 12,485 |
| `models.json` | 632 |
| Total files | 17,056,791 (~16.3 MiB) |

The static build also contains ~0.86 MB of JS/CSS. The largest emitted file is
`dense.json` at ~7.65 MiB, below the 25 MiB per-file limit. Compression was not
added because the artifact set is already static-host compatible.

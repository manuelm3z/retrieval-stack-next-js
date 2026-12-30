# Embedding model and dense retrieval

Phase 3 adds cached multilingual document embeddings and NumPy cosine search.
Spanish queries search the original English MDX chunks directly: no query
translation is performed.

## Model selection

Checked on 2026-12-29 against the Hugging Face API/model cards and current
`uv`-resolved package versions (`sentence-transformers 6.3.0`,
`transformers 5.27.1`, `torch 2.16.0`, `numpy 2.6.0`, Python 3.12.16).

Candidates considered for a small multilingual model usable for Spanish
queries against English documents and available to `transformers.js`:

| Candidate | Vocabulary/license | Dimensions | Python weights | Browser availability | Decision |
| --- | --- | ---: | --- | --- | --- |
| `intfloat/multilingual-e5-small` | 100+ languages, MIT | 384 | 470,641,600 B `model.safetensors` | Official-compatible conversion at `Xenova/multilingual-e5-small` with quantized ONNX weights | **Selected** |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 50+ languages, Apache-2.0 | 384 | 470,641,600 B `model.safetensors` | Available via transformers.js ecosystem, but a symmetric paraphrase model rather than a retrieval-trained E5 model | Rejected: weaker fit for query-to-passage retrieval |

Selected model identifiers and pinned revisions:

| Use | Repository | Revision | Output | Size |
| --- | --- | --- | --- | ---: |
| Python offline pipeline | `intfloat/multilingual-e5-small` | `614241f622f53c4eeff9890bdc4f31cfecc418b3` | 384 dimensions, L2-normalized | 492,795,290 B downloaded (`model.safetensors` + tokenizer/config files) |
| Browser query embedding (Phase 7) | `Xenova/multilingual-e5-small` | `761b726dd34fb83930e26aab4e9ac3899aa1fa78` | ONNX-compatible conversion of the same base model | `onnx/model_quantized.onnx`: 118,308,185 B; `onnx/model_fp16.onnx`: 235,336,732 B |

License recorded from the source repository: **MIT**. The `Xenova` repository
is an ONNX conversion of `intfloat/multilingual-e5-small` (its README names
the base model explicitly) and inherits the same base-model terms. Model
weights are served from the Hugging Face CDN in the browser demo, not from the
project's static host.

Model behavior verified from the pinned repository files:

- Architecture: BERT, 12 layers, hidden size 384.
- Pooling: mean tokens, followed by a normalization module (`modules.json`
  includes `2_Normalize`).
- Maximum sequence length: 512 tokens.
- Retrieval protocol: E5 uses `query: ` for queries and `passage: ` for
  documents. Both prefixes are constants in
  `pipeline/src/retrieval_stack/embeddings.py` and are passed explicitly by
  `DenseIndex.build` / `DenseIndex.search_text`.

## Embedding API and cache

`pipeline/src/retrieval_stack/embeddings.py` exposes:

```python
embed_texts(
    texts,
    model_id,
    revision,
    cache_dir,
    *,
    prefix="",
    batch_size=32,
    cache=True,
    encoder=None,
) -> np.ndarray
```

- Input text is normalized with NFKC, whitespace collapsed and trimmed
  (`normalize_text`, ID `nfkc-collapse-ws`). The stored text is
  `prefix + normalized_text`; the returned array is `float32` with shape
  `(len(texts), 384)` and unit-length rows (zero rows stay zero).
- Repeated or identically normalized texts within one call are encoded once.
  Vectors are cached individually under
  `cache_dir/<sha256>.npy` plus `cache_dir/<sha256>.json`.
- The cache key hashes the schema version, `model_id`, exact `revision`,
  prefix, normalization ID and normalized text. Changing any of those misses
  the old entry instead of reusing it.
- Entry metadata stores model/revision/prefix/normalization, text hash,
  dimensions, dtype and a SHA-256 hash of the float32 vector bytes. Missing
  pair files, malformed JSON, mismatched metadata, wrong dtype/shape, a
  non-finite or non-unit vector, or a vector hash mismatch raise
  `EmbeddingCacheError`; stale entries are never silently reused.
- Empty input returns shape `(0, 0)` without loading a model. Encoder output
  is validated for shape, row count and finiteness before normalization.
- `encoder` is an injectable `encode(...)` seam used by unit tests; production
  calls lazily load `SentenceTransformer(model_id, revision=revision)`.

## Dense cosine search

`pipeline/src/retrieval_stack/dense.py` provides:

- `cosine_scores(query_vector, vectors)`: validates dimensions/finiteness,
  computes cosine similarity in float64, clips to `[-1, 1]`, and returns zeros
  for a zero query or zero rows (no NaNs).
- `DenseIndex(chunks, vectors, model_id, revision)`: validates unique chunk
  IDs and vector shape, stores L2-normalized `float32` rows, and returns top-k
  `ScoredChunk` records.
- `DenseIndex.search(query_vector, top_k)`: validates `top_k` and query shape;
  returns `[]` for a zero query or `top_k == 0`; excludes zero document rows;
  breaks equal-score ties deterministically by `chunk_id` ascending (input
  order does not affect ranking).
- `DenseIndex.build(chunks, cache_dir=..., encoder=...)` embeds chunks with
  `passage: `; `DenseIndex.search_text(query, cache_dir=..., encoder=...)`
  embeds the query with `query: ` and searches. Blank queries return `[]`
  without encoding.

## Tests and semantic smoke fixture

`pipeline/tests/test_embeddings.py` covers cache hit/miss, key invalidation by
revision/prefix/model/text, normalized duplicates, zero-vector caching, stale
or corrupt entries raising instead of being reused, input validation and the
pinned revision passed to the model loader.

`pipeline/tests/test_dense.py` covers cosine ordering, zero queries/documents,
deterministic ties, validation, `query: `/`passage: ` prefixes and cache reuse.

`pipeline/tests/fixtures/e5_smoke_vectors.json` contains real vectors generated
once with the pinned E5 model for three excerpts from the pinned Next.js corpus
(caching, installation, layouts/pages) and three queries (two Spanish, one
English). The unit test loads the fixture offline and asserts each query ranks
its expected English page first; no network is used by unit tests.

## Measurements

Measured on 2026-12-29 on Apple M4 Pro, 24 GiB RAM, macOS 27.3.1, CPU device
(`device="cpu"`), Python 3.12.16, `sentence-transformers 6.3.0`,
`torch 2.16.0`.

| Phase | Measurement | Value |
| --- | --- | ---: |
| Download | `snapshot_download` of 9 needed files, 492,795,290 B, unauthenticated network | 11.074 s (network-dependent) |
| Model load | `SentenceTransformer(snapshot, local_files_only=True, device="cpu")` after Python imports | 0.869 s |
| Cold `embed_texts` | One Spanish query, process already running, includes `sentence_transformers` import + model load + encode + cache write | 3.853 s |
| Warm query encode | 3 queries as a batch, after 1 warm-up, 5 runs | 0.0108, 0.0091, 0.0096, 0.0093, 0.0094 s (median 0.0094 s) |
| Passage encode | 3 fixture passages as a batch, cold batch call | 0.0225 s |
| Cache hit | `embed_texts` for one previously cached query | 0.0003 s |

These are **Python offline CPU measurements**, not browser measurements.
Download/model-load time is reported separately from query encoding time.
I wire the browser dense query encoder with `transformers.js`, but
browser model load and query latency have not been measured in a real browser
in this environment yet.

## Cross-encoder reranker (Phase 5)

Phase 5 adds the optional multilingual cross-encoder
`Horizon-Labs/multilingual-reranker-small` (141M parameters, Apache-2.0,
revision `71cee4be46041e0d204350b57189e5903fe735e1`).

| Use | Repository | Revision | Output | Size |
| --- | --- | --- | --- | ---: |
| Python offline pipeline | `Horizon-Labs/multilingual-reranker-small` | `71cee4be46041e0d204350b57189e5903fe735e1` | One raw relevance logit per query/passage pair | `model.safetensors`: 562,581,852 B |
| Browser (Phase 7) | `Horizon-Labs/multilingual-reranker-small` | `71cee4be46041e0d204350b57189e5903fe735e1` | `dtype: "q8"` -> `onnx/model_quantized.onnx` | 268,407,694 B model; ~302,820,204 B total with tokenizer/config |

Selected after checking `onnx-community/gte-multilingual-reranker-base`
(transformers.js 4.4.0 rejects its custom `new` model type) and
`onnx-community/bge-reranker-v2-m3-ONNX` (570.7 MB quantized, about twice
this payload). `jinaai/jina-reranker-v2-base-multilingual` was rejected for
its CC-BY-NC-4.0 license. Python compatibility and the transformers.js direct
`AutoTokenizer`/`AutoModelForSequenceClassification` path were verified; see
`docs/reranking.md` for details, API, and latency measurements.

## Verify locally

From `pipeline/`:

```sh
uv run pytest -q
```

Expected: all tests pass (110 at the end of Phase 5), including dense, cache
and reranker tests, with no network access.

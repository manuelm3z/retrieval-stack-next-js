# Cross-encoder reranking

Phase 5 adds optional cross-encoder reranking over a configurable candidate
window (20–50 chunks) produced by the hybrid RRF search.

## Concept

BM25 and dense retrieval score a query and a passage independently: the query
is embedded or tokenized once, and each chunk is compared against it. A
cross-encoder instead reads the query and one candidate passage together in
the same transformer input and outputs one relevance score. This is slower
because the model runs once per candidate pair, so it is used only after a
cheap broad filter (hybrid RRF) has reduced thousands of chunks to 20–50
candidates.

## Model

Verified on 2026-12-29 against the Hugging Face API/model card, the pinned
transformers.js version (`@huggingface/transformers 4.4.0`) and the project's
Python environment (`sentence-transformers 6.3.0`, `transformers 5.27.1`,
`torch 2.16.0`, Python 3.12.16).

| Candidate | Languages/license | Parameters | Python weights | Browser ONNX | Decision |
| --- | --- | ---: | --- | --- | --- |
| `Horizon-Labs/multilingual-reranker-small` | 40+ including `es`/`en`, Apache-2.0, based on `jhu-clsp/mmBERT-small` (ModernBERT) | 141M | `model.safetensors`: 562,581,852 B | `onnx/model_quantized.onnx` (q8): 268,407,694 B; full ONNX: 563,099,934 B | **Selected** |
| `onnx-community/gte-multilingual-reranker-base` | 70+ languages, base `Alibaba-NLP/gte-multilingual-reranker-base` Apache-2.0 | 306M | — | q8: 340,858,200 B | Rejected: transformers.js 4.4.0 fails with `Unsupported model type: new` (custom `new-impl` config) |
| `onnx-community/bge-reranker-v2-m3-ONNX` | multilingual, base `BAAI/bge-reranker-v2-m3` Apache-2.0 | 568M | — | q8: 570,727,094 B | Rejected: roughly twice the quantized browser payload; pipeline fits size constraints with the 141M model |
| `jinaai/jina-reranker-v2-base-multilingual` | multilingual, **CC-BY-NC-4.0** | 278M | — | q8: 279,577,152 B | Rejected: non-commercial license and custom flash-attention code |

Selected identifiers and pinned revisions:

| Use | Repository | Revision | Notes |
| --- | --- | --- | --- |
| Python offline pipeline | `Horizon-Labs/multilingual-reranker-small` | `71cee4be46041e0d204350b57189e5903fe735e1` | `CrossEncoder` runs on CPU, one raw logit per pair; higher is better |
| Browser (Phase 7) | `Horizon-Labs/multilingual-reranker-small` | `71cee4be46041e0d204350b57189e5903fe735e1` | Same repository; `dtype: "q8"` maps to `onnx/model_quantized.onnx` |

License recorded from the model card: **Apache-2.0**. The browser payload is
the quantized ONNX model plus tokenizer/config files served from the Hugging
Face CDN: 268,407,694 + 34,363,439 + 46,440 + 1,995 + 636 = **302,820,204 B**
(~289 MiB), loaded only when the user enables reranking.

Compatibility checks performed:

- Python: `CrossEncoder(model_id, revision=..., device="cpu", max_length=512)`
  loads the pinned revision and produces expected scores for Spanish queries
  against English passages (e.g. `¿Qué es Next.js?` scored `0.9986` against a
  Next.js passage and `0.0229` against a CSS passage after sigmoid).
- Browser: with `@huggingface/transformers 4.4.0`, the `text-classification`
  pipeline loads the repo, but its pair-argument wrapper does not pass
  `text_pair`. The direct `AutoTokenizer` + `AutoModelForSequenceClassification`
  path works and matches the Python ranking (raw logits `6.5355` vs
  `-3.7277` for the same Spanish query against a Next.js passage and a CSS
  passage). Phase 7 will use the direct tokenizer/model path with
  `revision` pinned and `dtype: "q8"`.

## API

`pipeline/src/retrieval_stack/rerank.py` exposes:

```python
rerank(
    query: str,
    candidates: Iterable[ScoredChunk],
    model: PairScorer,
    top_n: int = 20,
) -> list[ScoredChunk]
```

- `candidates` is the selected candidate window (at most 50 records; more
  raises `RerankError`). Candidates are the hybrid RRF top 20–50 chunks.
- `model` exposes `predict(pairs)` (for example a `sentence-transformers`
  `CrossEncoder`). `load_reranker()` builds one with the pinned model and
  revision, `device="cpu"` and `max_length=512`.
- The query and each candidate's chunk text are passed as pairs; only the
  supplied candidates are scored and returned, with the original `Chunk`
  objects preserved. No new chunks are introduced.
- Each result is a `ScoredChunk` whose `score` is the raw model score. Results
  are sorted by score descending; equal scores break ties deterministically by
  `chunk_id` ascending, so input order does not affect ranking.
- `top_n` must be a non-negative integer. `top_n = 0`, empty candidates, blank
  queries and blank queries never invoke the model and return `[]`. When fewer
  than `top_n` candidates exist, all of them are returned.
- Model output must contain one finite numeric score per candidate (a
  single-column 2D array is also accepted); otherwise `RerankError` is raised.
- `load_reranker(model_id=..., revision=...)` lazy-imports
  `sentence_transformers.CrossEncoder` and validates identifiers and
  `max_length`.

## Tests

`pipeline/tests/test_rerank.py` mocks the model and covers:

- a score order different from the input order, with candidate identity
  preserved (`chunk is` checks);
- stable tie-breaking by `chunk_id` independent of input order;
- empty candidates, blank query and `top_n = 0` without model calls;
- fewer-than-`top_n` candidates;
- truncation to `top_n` with only candidates returned;
- single-column 2D model output;
- validation of query, `top_n`, candidates, model interface, the 50-candidate
  window and invalid/non-finite/non-numeric model output;
- `load_reranker` pinning the model ID, revision, `device="cpu"` and
  `max_length=512`.

Run from `pipeline/`:

```sh
uv run pytest -q
```

Expected: all tests pass (110 at the end of Phase 5).

## Measurements

Measured on 2026-12-29 on Apple M4 Pro, 24 GiB RAM, macOS 27.3.1, CPU device,
Python 3.12.16, `sentence-transformers 6.3.0`, `torch 2.16.0`. Candidates came
from the pinned corpus (`038bada18562e9fbc3485306c97cfda058c8496e`, fixed
chunker), the two questions in `data/questions/questions.json`, BM25 + dense
`source_top_k = 50`, RRF `k = 60`, candidate windows sliced to top 20 and top
50, and `top_n = 10` results returned.

| Measurement | Window 20 | Window 50 |
| --- | ---: | ---: |
| Model load from local HF cache (cold, includes `CrossEncoder` init) | 4.171 s (once) | — |
| First scoring call per question (cold process, includes lazy warmup) | 0.7451 s, 0.4089 s | 1.3492 s, 1.2549 s |
| Warm scoring, mean of two questions (1 warm-up, 5 runs) | median 0.485 s (0.457–0.529 s) | median 1.409 s (1.252–1.420 s) |
| Warm `q001` (es), median of 5 runs | 0.4564 s | 1.2613 s |
| Warm `q002` (en), median of 5 runs | 0.4535 s | 1.1543 s |
| Results returned per query | 10 | 10 |

Protocol: model weights were already in the local Hugging Face cache, so no
download is included in model load. For each window size, one warm-up pass
runs both questions, then five timed passes run each question once and divide
by two; per-question timings run the same query five times after one warm-up.
These are **Python offline CPU measurements**, not browser measurements. The
browser reranker latency with transformers.js will be measured separately in
Phase 7. The window-50 run costs roughly 2.5–3× the window-20 run because the
cross-encoder scores every candidate pair.

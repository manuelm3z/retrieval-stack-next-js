import { describe, expect, it, vi } from "vitest";
import {
  ARTIFACT_SCHEMA,
  loadArtifacts,
  validateManifest,
  type ArtifactManifest,
  type BM25Artifact,
  type Chunk,
} from "./artifacts";
import { BM25Index } from "./bm25";

function base64Float32(values: number[]): string {
  const bytes = new Uint8Array(values.length * 4);
  const view = new DataView(bytes.buffer);
  values.forEach((value, index) => view.setFloat32(index * 4, value, true));
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary);
}

const chunks: Chunk[] = [
  {
    chunk_id: "docs/a.mdx::fixed::0000",
    page_path: "docs/a.mdx",
    heading_path: ["Alpha"],
    text: "Alpha guide covers installation.",
  },
  {
    chunk_id: "docs/b.mdx::fixed::0000",
    page_path: "docs/b.mdx",
    heading_path: ["Beta"],
    text: "Beta guide covers routing.",
  },
];

const manifest: ArtifactManifest = {
  schema_version: 1,
  artifact_schema: ARTIFACT_SCHEMA,
  corpus: { revision: "abc", chunks: 2, pages: 2 },
  chunker: "fixed",
  chunker_config: { chunk_size_tokens: 160, overlap_tokens: 32 },
  bm25: { k1: 1.5, b: 0.75, tokenizer: "nfkc-lower-alnum" },
  dense: {
    model_id: "intfloat/multilingual-e5-small",
    revision: "rev",
    dimensions: 2,
    browser_model_id: "Xenova/multilingual-e5-small",
    browser_model_revision: "brev",
    browser_dtype: "q8",
    vectors_file: "dense.json",
  },
  rrf: { k: 60, source_top_k: 20 },
  reranker: {
    model_id: "Horizon-Labs/multilingual-reranker-small",
    revision: "rrev",
    browser_dtype: "q8",
    max_sequence_length: 512,
    candidates: 20,
    top_n: 10,
  },
  evaluation: {
    variants: ["bm25", "dense", "rrf", "rrf_rerank"],
    top_k: 10,
    recall_k_values: [1, 5, 10],
    metrics_file: "metrics.json",
  },
  files: [
    { path: "bm25.json", bytes: 1, sha256: "a".repeat(64) },
    { path: "chunks.json", bytes: 1, sha256: "a".repeat(64) },
    { path: "dense.json", bytes: 1, sha256: "a".repeat(64) },
    { path: "metrics.json", bytes: 1, sha256: "a".repeat(64) },
    { path: "models.json", bytes: 1, sha256: "a".repeat(64) },
  ],
};

describe("artifact manifest validation", () => {
  it("accepts a valid manifest", () => {
    expect(validateManifest(manifest)).toEqual(manifest);
  });

  it("rejects schema version and artifact schema mismatches", () => {
    expect(() => validateManifest({ ...manifest, schema_version: 2 })).toThrow(
      /schema_version/,
    );
    expect(() =>
      validateManifest({ ...manifest, artifact_schema: "other" }),
    ).toThrow(/artifact_schema/);
  });

  it("rejects missing required files and bad file entries", () => {
    expect(() =>
      validateManifest({
        ...manifest,
        files: manifest.files.filter((file) => file.path !== "dense.json"),
      }),
    ).toThrow(/missing required files/);
    expect(() => validateManifest({ ...manifest, files: "nope" })).toThrow();
    expect(() =>
      validateManifest({
        ...manifest,
        files: [{ path: "bm25.json", bytes: -1, sha256: "abc" }],
      }),
    ).toThrow();
  });

  it("loads the artifact bundle and decodes dense vectors", async () => {
    const bm25Artifact: BM25Artifact = new BM25Index(chunks).toArtifact(chunks);
    const payloads: Record<string, unknown> = {
      "https://example.test/artifacts/manifest.json": manifest,
      "https://example.test/artifacts/bm25.json": bm25Artifact,
      "https://example.test/artifacts/chunks.json": {
        schema_version: 1,
        chunks,
      },
      "https://example.test/artifacts/dense.json": {
        schema_version: 1,
        model_id: "intfloat/multilingual-e5-small",
        revision: "rev",
        dimensions: 2,
        browser_model_id: "Xenova/multilingual-e5-small",
        browser_model_revision: "brev",
        browser_dtype: "q8",
        query_prefix: "query: ",
        dtype: "float32",
        encoding: "base64-le",
        count: 2,
        vectors: base64Float32([1, 0, 0, 1]),
      },
      "https://example.test/artifacts/metrics.json": {
        schema_version: 1,
        pipeline: "python_offline_cpu",
        variants: {
          bm25: {
            metrics: {
              overall: { questions: 1, "recall@1": 1, "recall@5": 1, "recall@10": 1, mrr: 1 },
            },
            latency_ms: { runs: 1, median_ms: 1, p95_ms: 1, min_ms: 1, max_ms: 1 },
            questions: [],
          },
        },
      },
      "https://example.test/artifacts/models.json": {
        schema_version: 1,
        dense: {
          model_id: "Xenova/multilingual-e5-small",
          revision: "brev",
          dtype: "q8",
          query_prefix: "query: ",
        },
        reranker: {
          model_id: "Horizon-Labs/multilingual-reranker-small",
          revision: "rrev",
          dtype: "q8",
          onnx_file: "onnx/model_quantized.onnx",
          max_sequence_length: 512,
          candidates: 20,
          top_n: 10,
        },
        evaluation: { scope: "python_offline_cpu", model_load_ms: {} },
      },
    };
    const fetchMock = vi.fn(async (url: string) => ({
      ok: true,
      status: 200,
      json: async () => payloads[url],
    }));
    vi.stubGlobal("fetch", fetchMock);

    const bundle = await loadArtifacts("https://example.test/artifacts");
    expect(bundle.chunks).toHaveLength(2);
    expect(Array.from(bundle.denseVectors)).toEqual([1, 0, 0, 1]);
    expect(bundle.bm25.doc_count).toBe(2);
    expect(fetchMock).toHaveBeenCalledTimes(6);

    vi.unstubAllGlobals();
  });

  it("reports fetch failures", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({ ok: false, status: 404, json: async () => ({}) })),
    );
    await expect(loadArtifacts("https://example.test/artifacts")).rejects.toThrow(
      /HTTP 404/,
    );
    vi.unstubAllGlobals();
  });
});

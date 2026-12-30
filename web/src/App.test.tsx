import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import type { ArtifactBundle, Chunk } from "./lib/artifacts";
import { BM25Index } from "./lib/bm25";

const mocks = vi.hoisted(() => ({
  loadArtifacts: vi.fn(),
  createQueryEmbedder: vi.fn(),
  createBrowserReranker: vi.fn(),
}));

vi.mock("./lib/artifacts", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./lib/artifacts")>();
  return { ...actual, loadArtifacts: mocks.loadArtifacts };
});

vi.mock("./lib/dense", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./lib/dense")>();
  return { ...actual, createQueryEmbedder: mocks.createQueryEmbedder };
});

vi.mock("./lib/rerank", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./lib/rerank")>();
  return { ...actual, createBrowserReranker: mocks.createBrowserReranker };
});

const chunks: Chunk[] = [
  {
    chunk_id: "docs/alpha.mdx::fixed::0000",
    page_path: "docs/alpha.mdx",
    heading_path: ["Alpha"],
    text: "Alpha guide covers installation and setup.",
  },
  {
    chunk_id: "docs/beta.mdx::fixed::0000",
    page_path: "docs/beta.mdx",
    heading_path: ["Beta"],
    text: "Beta guide covers routing and layouts.",
  },
];

const VARIANT_NAMES = ["bm25", "dense", "rrf", "rrf_rerank"] as const;
const LATENCIES: Record<string, { median: number; p95: number }> = {
  bm25: { median: 3.2562, p95: 4.0738 },
  dense: { median: 9.3306, p95: 9.9305 },
  rrf: { median: 11.823, p95: 12.3972 },
  rrf_rerank: { median: 403.9038, p95: 607.2813 },
};

function makeBundle(): ArtifactBundle {
  const bm25 = new BM25Index(chunks).toArtifact(chunks);
  const variants = Object.fromEntries(
    VARIANT_NAMES.map((name) => [
      name,
      {
        metrics: {
          overall: {
            questions: 2,
            "recall@1": 0.417,
            "recall@5": 0.75,
            "recall@10": 0.75,
            mrr: 1,
          },
          es: {
            questions: 1,
            "recall@1": 0.333,
            "recall@5": 1,
            "recall@10": 1,
            mrr: 1,
          },
          en: {
            questions: 1,
            "recall@1": 0.5,
            "recall@5": 0.5,
            "recall@10": 0.5,
            mrr: 1,
          },
        },
        latency_ms: {
          runs: 10,
          median_ms: LATENCIES[name].median,
          p95_ms: LATENCIES[name].p95,
          min_ms: 1,
          max_ms: LATENCIES[name].p95,
        },
        questions: [],
      },
    ]),
  );

  return {
    manifest: {
      schema_version: 1,
      artifact_schema: "retrieval-stack-artifacts",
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
        candidates: 2,
        top_n: 2,
      },
      evaluation: {
        variants: [...VARIANT_NAMES],
        top_k: 2,
        recall_k_values: [1, 5, 10],
        metrics_file: "metrics.json",
      },
      files: [],
    },
    chunks,
    bm25,
    dense: {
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
      vectors: "",
    },
    metrics: {
      schema_version: 1,
      pipeline: "python_offline_cpu",
      questions: { count: 2, by_language: { en: 1, es: 1 } },
      evaluation: {
        variants: [...VARIANT_NAMES],
        top_k: 2,
        recall_k_values: [1, 5, 10],
      },
      variants,
    },
    models: {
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
        candidates: 2,
        top_n: 2,
      },
      evaluation: {
        scope: "python_offline_cpu",
        model_load_ms: { dense_encoder_ms: 3537.9551, reranker_ms: 1094.6231 },
      },
    },
    denseVectors: Float32Array.from([1, 0, 0, 1]),
  };
}

beforeEach(() => {
  vi.clearAllMocks();
  mocks.loadArtifacts.mockResolvedValue(makeBundle());
  mocks.createQueryEmbedder.mockReturnValue(async () => new Float64Array([1, 0]));
  mocks.createBrowserReranker.mockReturnValue({
    scorePairs: async (pairs: ReadonlyArray<readonly [string, string]>) =>
      pairs.map(() => 1),
  });
});

describe("App", () => {
  it("renders the evaluation table and attribution and switches language", async () => {
    render(<App />);

    expect(await screen.findByRole("table")).toBeInTheDocument();
    expect(screen.getByText(/Page-level retrieval quality/)).toBeInTheDocument();
    expect(
      screen.getByText(/Documentation excerpts and derived retrieval artifacts/),
    ).toBeInTheDocument();
    expect(screen.getByText("3.3")).toBeInTheDocument();
    expect(screen.getByText("403.9")).toBeInTheDocument();
    expect(
      screen.getByText(/Python offline on CPU \(scope: python_offline_cpu\)/),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/dense encoder 3538\.0 ms, reranker 1094\.6 ms/),
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Español" }));

    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(
      "Stack de recuperación sobre la documentación de Next.js",
    );
    expect(screen.getByText(/fragmentos de documentación/)).toBeInTheDocument();
    expect(screen.getByText("Latencia mediana (ms)")).toBeInTheDocument();
    expect(screen.getByText("Latencia p95 (ms)")).toBeInTheDocument();
    expect(document.documentElement.lang).toBe("es");
  });

  it("submits a query, shows BM25 first and then dense and hybrid results", async () => {
    let resolveEmbedding: (vector: Float64Array) => void = () => {};
    mocks.createQueryEmbedder.mockReturnValue(
      () =>
        new Promise<Float64Array>((resolve) => {
          resolveEmbedding = resolve;
        }),
    );
    render(<App />);
    const input = await screen.findByLabelText("Query");
    fireEvent.change(input, { target: { value: "installation" } });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));

    expect(screen.getByRole("heading", { name: "BM25" })).toBeInTheDocument();
    expect(
      await screen.findAllByRole("link", { name: "docs/alpha.mdx" }),
    ).toHaveLength(1);
    expect(screen.getAllByRole("status")[0]).toHaveTextContent(
      "Loading the embedding model",
    );

    resolveEmbedding(new Float64Array([1, 0]));
    await waitFor(() =>
      expect(
        screen.getAllByRole("link", { name: "docs/alpha.mdx" }).length,
      ).toBeGreaterThanOrEqual(3),
    );
    expect(
      screen.getByRole("heading", { name: "Hybrid (RRF)" }),
    ).toBeInTheDocument();
    expect(screen.getByText(/The reranker is optional/)).toBeInTheDocument();
    expect(
      mocks.createQueryEmbedder.mock.results[0].value,
    ).toBeTypeOf("function");
  });

  it("shows validation for an empty query and no-result states", async () => {
    mocks.createQueryEmbedder.mockReturnValue(
      async () => new Float64Array([0, 0]),
    );
    render(<App />);
    const searchButton = await screen.findByRole("button", {
      name: "Search",
    });
    fireEvent.click(searchButton);
    expect(screen.getByRole("alert")).toHaveTextContent(
      "Enter a query to search.",
    );

    fireEvent.change(screen.getByLabelText("Query"), {
      target: { value: "zzzzunknown" },
    });
    fireEvent.click(searchButton);
    await waitFor(() =>
      expect(
        screen.getAllByText("No results in this list.").length,
      ).toBe(3),
    );
  });

  it("keeps BM25 usable when the embedding model fails", async () => {
    mocks.createQueryEmbedder.mockReturnValue(async () => {
      throw new Error("model load failed");
    });
    render(<App />);
    fireEvent.change(await screen.findByLabelText("Query"), {
      target: { value: "installation" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));

    expect(
      await screen.findByText(/The embedding model could not load/),
    ).toBeInTheDocument();
    expect(screen.getByText("model load failed")).toBeInTheDocument();
    expect(
      screen.getAllByRole("link", { name: "docs/alpha.mdx" }).length,
    ).toBe(1);
    expect(
      screen.getByText(/Hybrid results need the embedding model/),
    ).toBeInTheDocument();
  });

  it("runs the optional reranker only when it is enabled", async () => {
    const scorePairs = vi.fn(
      async (pairs: ReadonlyArray<readonly [string, string]>) =>
        pairs.map(() => 1),
    );
    mocks.createBrowserReranker.mockReturnValue({ scorePairs });

    render(<App />);
    fireEvent.change(await screen.findByLabelText("Query"), {
      target: { value: "installation" },
    });
    fireEvent.click(
      screen.getByRole("checkbox", { name: /Enable cross-encoder reranker/ }),
    );
    fireEvent.click(screen.getByRole("button", { name: "Search" }));

    await waitFor(() =>
      expect(
        screen.getAllByRole("link", { name: "docs/alpha.mdx" }).length,
      ).toBeGreaterThanOrEqual(4),
    );
    expect(scorePairs).toHaveBeenCalledTimes(1);
    expect(scorePairs.mock.calls[0][0][0][0]).toBe("installation");
    expect(
      screen.getByRole("heading", { name: "Hybrid + reranker" }),
    ).toBeInTheDocument();
  });
});

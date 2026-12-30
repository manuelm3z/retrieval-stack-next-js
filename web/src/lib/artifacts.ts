import { decodeFloat32Base64 } from "./dense";

export interface Chunk {
  chunk_id: string;
  page_path: string;
  heading_path: string[];
  text: string;
}

export interface ScoredChunk {
  chunk: Chunk;
  score: number;
}

export interface ManifestFile {
  path: string;
  bytes: number;
  sha256: string;
}

export interface ArtifactManifest {
  schema_version: number;
  artifact_schema: string;
  corpus: {
    revision: string | null;
    chunks: number;
    pages: number;
  };
  chunker: string;
  chunker_config: Record<string, number>;
  bm25: {
    k1: number;
    b: number;
    tokenizer: string;
  };
  dense: {
    model_id: string;
    revision: string;
    dimensions: number;
    browser_model_id: string;
    browser_model_revision: string;
    browser_dtype: string;
    vectors_file: string;
  };
  rrf: {
    k: number;
    source_top_k: number;
  };
  reranker: {
    model_id: string;
    revision: string;
    browser_dtype: string;
    max_sequence_length: number;
    candidates: number;
    top_n: number;
  };
  evaluation: {
    variants: string[];
    top_k: number;
    recall_k_values: number[];
    metrics_file: string;
  };
  files: ManifestFile[];
}

export interface BM25Artifact {
  schema_version: number;
  tokenizer: string;
  k1: number;
  b: number;
  doc_count: number;
  avg_doc_length: number;
  doc_lengths: number[];
  chunks: Array<{ chunk_id: string; page_path: string }>;
  postings: Record<string, Array<[number, number]>>;
}

export interface ChunksArtifact {
  schema_version: number;
  chunks: Chunk[];
}

export interface DenseArtifact {
  schema_version: number;
  model_id: string;
  revision: string;
  dimensions: number;
  browser_model_id: string;
  browser_model_revision: string;
  browser_dtype: string;
  query_prefix: string;
  dtype: string;
  encoding: string;
  count: number;
  vectors: string;
}

export interface ModelsArtifact {
  schema_version: number;
  dense: {
    model_id: string;
    revision: string;
    dtype: string;
    query_prefix: string;
  };
  reranker: {
    model_id: string;
    revision: string;
    dtype: string;
    onnx_file: string;
    max_sequence_length: number;
    candidates: number;
    top_n: number;
  };
  evaluation: {
    scope: string;
    model_load_ms: Record<string, number>;
  };
}

export interface MetricGroup {
  questions: number;
  "recall@1": number;
  "recall@5": number;
  "recall@10": number;
  mrr: number;
}

export interface LatencySummary {
  runs: number;
  median_ms: number;
  p95_ms: number;
  min_ms: number;
  max_ms: number;
}

export interface VariantMetrics {
  metrics: Record<string, MetricGroup>;
  latency_ms: LatencySummary;
  questions: Array<{
    id: string;
    language: string;
    ranked_pages: string[];
    relevant_pages: string[];
    metrics: Record<string, number>;
  }>;
}

export interface EvaluationMetrics {
  schema_version: number;
  pipeline: string;
  corpus?: { revision: string | null; chunks: number; pages: number };
  questions?: { count: number; by_language: Record<string, number> };
  latency_protocol?: {
    scope: string;
    model_load_ms?: Record<string, number>;
    query_embedding_cache?: boolean;
    model_load_included?: boolean;
  };
  evaluation?: { variants: string[]; top_k: number; recall_k_values: number[] };
  variants: Record<string, VariantMetrics>;
}

export interface ArtifactBundle {
  manifest: ArtifactManifest;
  chunks: Chunk[];
  bm25: BM25Artifact;
  dense: DenseArtifact;
  metrics: EvaluationMetrics;
  models: ModelsArtifact;
  denseVectors: Float32Array;
}

export const SUPPORTED_SCHEMA_VERSION = 1;
export const ARTIFACT_SCHEMA = "retrieval-stack-artifacts";
export const REQUIRED_ARTIFACT_FILES = [
  "bm25.json",
  "chunks.json",
  "dense.json",
  "metrics.json",
  "models.json",
] as const;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function requireObject(value: unknown, label: string): Record<string, unknown> {
  if (!isRecord(value)) {
    throw new Error(`${label} must be a JSON object`);
  }
  return value;
}

function requireString(value: unknown, label: string): string {
  if (typeof value !== "string" || value.length === 0) {
    throw new Error(`${label} must be a non-empty string`);
  }
  return value;
}

function requireNumber(value: unknown, label: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(`${label} must be a finite number`);
  }
  return value;
}

export function validateManifest(raw: unknown): ArtifactManifest {
  const record = requireObject(raw, "manifest");
  if (record.schema_version !== SUPPORTED_SCHEMA_VERSION) {
    throw new Error(
      `manifest schema_version must be ${SUPPORTED_SCHEMA_VERSION}, got ${JSON.stringify(record.schema_version)}`,
    );
  }
  if (record.artifact_schema !== ARTIFACT_SCHEMA) {
    throw new Error(
      `manifest artifact_schema must be ${ARTIFACT_SCHEMA}, got ${JSON.stringify(record.artifact_schema)}`,
    );
  }

  const corpus = requireObject(record.corpus, "manifest.corpus");
  if (
    corpus.revision !== null &&
    (typeof corpus.revision !== "string" || corpus.revision.length === 0)
  ) {
    throw new Error("manifest.corpus.revision must be a commit SHA string or null");
  }
  const chunksCount = requireNumber(corpus.chunks, "manifest.corpus.chunks");
  requireString(record.chunker, "manifest.chunker");
  requireObject(record.chunker_config, "manifest.chunker_config");
  requireObject(record.bm25, "manifest.bm25");
  const dense = requireObject(record.dense, "manifest.dense");
  requireString(dense.model_id, "manifest.dense.model_id");
  requireString(dense.revision, "manifest.dense.revision");
  requireNumber(dense.dimensions, "manifest.dense.dimensions");
  requireString(dense.browser_model_id, "manifest.dense.browser_model_id");
  requireString(
    dense.browser_model_revision,
    "manifest.dense.browser_model_revision",
  );
  requireObject(record.rrf, "manifest.rrf");
  requireObject(record.reranker, "manifest.reranker");
  requireObject(record.evaluation, "manifest.evaluation");

  if (!Array.isArray(record.files)) {
    throw new Error("manifest.files must be an array");
  }
  const files: ManifestFile[] = record.files.map((entry, index) => {
    const file = requireObject(entry, `manifest.files[${index}]`);
    return {
      path: requireString(file.path, `manifest.files[${index}].path`),
      bytes: requireNumber(file.bytes, `manifest.files[${index}].bytes`),
      sha256: requireString(file.sha256, `manifest.files[${index}].sha256`),
    };
  });
  const names = new Set(files.map((file) => file.path));
  const missing = REQUIRED_ARTIFACT_FILES.filter((name) => !names.has(name));
  if (missing.length > 0) {
    throw new Error(`manifest.files is missing required files: ${missing.join(", ")}`);
  }
  if (files.length !== REQUIRED_ARTIFACT_FILES.length) {
    throw new Error("manifest.files contains unexpected entries");
  }

  return {
    ...record,
    corpus: {
      revision: corpus.revision as string | null,
      chunks: chunksCount,
      pages: requireNumber(corpus.pages, "manifest.corpus.pages"),
    },
    files,
  } as unknown as ArtifactManifest;
}

function requireSchemaVersion(payload: unknown, label: string): Record<string, unknown> {
  const record = requireObject(payload, label);
  if (record.schema_version !== SUPPORTED_SCHEMA_VERSION) {
    throw new Error(
      `${label} schema_version must be ${SUPPORTED_SCHEMA_VERSION}, got ${JSON.stringify(record.schema_version)}`,
    );
  }
  return record;
}

async function fetchJson(url: string): Promise<unknown> {
  let response: Response;
  try {
    response = await fetch(url);
  } catch (error) {
    throw new Error(
      `Could not fetch ${url}: ${error instanceof Error ? error.message : String(error)}`,
      { cause: error },
    );
  }
  if (!response.ok) {
    throw new Error(`Could not fetch ${url}: HTTP ${response.status}`);
  }
  try {
    return await response.json();
  } catch (error) {
    throw new Error(
      `Could not parse ${url}: ${error instanceof Error ? error.message : String(error)}`,
      { cause: error },
    );
  }
}

export async function loadArtifacts(
  baseUrl = `${import.meta.env.BASE_URL}artifacts/`,
): Promise<ArtifactBundle> {
  const base = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;

  const manifest = validateManifest(await fetchJson(`${base}manifest.json`));

  const [bm25Raw, chunksRaw, denseRaw, metricsRaw, modelsRaw] = await Promise.all([
    fetchJson(`${base}bm25.json`),
    fetchJson(`${base}chunks.json`),
    fetchJson(`${base}dense.json`),
    fetchJson(`${base}metrics.json`),
    fetchJson(`${base}models.json`),
  ]);

  const bm25 = requireSchemaVersion(bm25Raw, "bm25.json") as unknown as BM25Artifact;
  const chunksRecord = requireSchemaVersion(chunksRaw, "chunks.json");
  if (!Array.isArray(chunksRecord.chunks)) {
    throw new Error("chunks.json chunks must be an array");
  }
  const chunks = chunksRecord.chunks as Chunk[];
  for (const chunk of chunks) {
    if (
      !isRecord(chunk) ||
      typeof chunk.chunk_id !== "string" ||
      typeof chunk.page_path !== "string" ||
      typeof chunk.text !== "string" ||
      !Array.isArray(chunk.heading_path)
    ) {
      throw new Error("chunks.json contains an invalid chunk record");
    }
  }
  const dense = requireSchemaVersion(denseRaw, "dense.json") as unknown as DenseArtifact;
  const metrics = requireSchemaVersion(
    metricsRaw,
    "metrics.json",
  ) as unknown as EvaluationMetrics;
  const models = requireSchemaVersion(
    modelsRaw,
    "models.json",
  ) as unknown as ModelsArtifact;

  if (metrics.variants === null || !isRecord(metrics.variants)) {
    throw new Error("metrics.json variants must be an object");
  }
  if (chunks.length !== manifest.corpus.chunks) {
    throw new Error(
      `manifest says ${manifest.corpus.chunks} chunks but chunks.json has ${chunks.length}`,
    );
  }
  if (dense.count !== chunks.length) {
    throw new Error(
      `dense.json has ${dense.count} vectors for ${chunks.length} chunks`,
    );
  }

  const denseVectors = decodeFloat32Base64(
    dense.vectors,
    dense.count,
    dense.dimensions,
  );

  return {
    manifest,
    chunks,
    bm25,
    dense,
    metrics,
    models,
    denseVectors,
  };
}

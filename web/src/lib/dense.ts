import type { Chunk, ScoredChunk } from "./artifacts";
import { compareStrings } from "./bm25";

export const DEFAULT_TOP_K = 10;
export const QUERY_PREFIX = "query: ";

export function normalizeText(text: string): string {
  if (typeof text !== "string") {
    throw new TypeError("text must be a string");
  }
  return text.normalize("NFKC").split(/\s+/).filter(Boolean).join(" ");
}

export function decodeFloat32Base64(
  encoded: string,
  count: number,
  dimensions: number,
): Float32Array {
  if (typeof encoded !== "string") {
    throw new TypeError("encoded vectors must be a string");
  }
  if (!Number.isInteger(count) || count < 0) {
    throw new RangeError("count must be a non-negative integer");
  }
  if (!Number.isInteger(dimensions) || dimensions <= 0) {
    throw new RangeError("dimensions must be positive");
  }
  let binary: string;
  try {
    binary = atob(encoded);
  } catch (error) {
    throw new Error(
      `invalid base64 vectors: ${error instanceof Error ? error.message : String(error)}`,
      { cause: error },
    );
  }
  const byteLength = count * dimensions * 4;
  if (binary.length !== byteLength) {
    throw new Error(
      `expected ${byteLength} vector bytes for ${count} x ${dimensions} float32 values, got ${binary.length}`,
    );
  }
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  const view = new DataView(bytes.buffer);
  const values = new Float32Array(count * dimensions);
  for (let index = 0; index < values.length; index += 1) {
    values[index] = view.getFloat32(index * 4, true);
  }
  return values;
}

export function cosineScores(
  queryVector: ArrayLike<number>,
  vectors: Float32Array,
  count: number,
  dimensions: number,
): Float64Array {
  if (queryVector.length !== dimensions) {
    throw new RangeError(
      `query dimension ${queryVector.length} does not match vector dimension ${dimensions}`,
    );
  }
  let queryNormSquared = 0;
  for (let index = 0; index < dimensions; index += 1) {
    const value = queryVector[index];
    if (!Number.isFinite(value)) {
      throw new RangeError("query_vector must contain only finite values");
    }
    queryNormSquared += value * value;
  }
  const scores = new Float64Array(count);
  if (queryNormSquared === 0) {
    return scores;
  }
  const queryNorm = Math.sqrt(queryNormSquared);

  for (let row = 0; row < count; row += 1) {
    const offset = row * dimensions;
    let dot = 0;
    let rowNormSquared = 0;
    for (let column = 0; column < dimensions; column += 1) {
      const value = vectors[offset + column];
      if (!Number.isFinite(value)) {
        throw new RangeError("vectors must contain only finite values");
      }
      dot += value * queryVector[column];
      rowNormSquared += value * value;
    }
    if (rowNormSquared === 0) {
      scores[row] = 0;
      continue;
    }
    const cosine = dot / (Math.sqrt(rowNormSquared) * queryNorm);
    scores[row] = Math.min(1, Math.max(-1, cosine));
  }
  return scores;
}

export class DenseIndex {
  readonly chunks: Chunk[];
  readonly vectors: Float32Array;
  readonly dimensions: number;

  constructor(chunks: Chunk[], vectors: Float32Array, dimensions: number) {
    if (!Number.isInteger(dimensions) || dimensions <= 0) {
      throw new RangeError("dimensions must be positive");
    }
    if (vectors.length !== chunks.length * dimensions) {
      throw new Error(
        `expected ${chunks.length * dimensions} vector values for ${chunks.length} chunks, got ${vectors.length}`,
      );
    }
    this.chunks = chunks.map((chunk) => ({ ...chunk }));
    this.vectors = vectors;
    this.dimensions = dimensions;
  }

  search(queryVector: ArrayLike<number>, topK = DEFAULT_TOP_K): ScoredChunk[] {
    if (!Number.isInteger(topK)) {
      throw new TypeError("top_k must be an integer");
    }
    if (topK < 0) {
      throw new RangeError(`top_k must be non-negative, got ${topK}`);
    }
    if (queryVector.length !== this.dimensions) {
      throw new RangeError(
        `query dimension ${queryVector.length} does not match index dimension ${this.dimensions}`,
      );
    }
    if (topK === 0 || this.dimensions === 0) {
      return [];
    }
    let queryNormSquared = 0;
    for (let index = 0; index < this.dimensions; index += 1) {
      const value = queryVector[index];
      if (!Number.isFinite(value)) {
        throw new RangeError("query_vector must contain only finite values");
      }
      queryNormSquared += value * value;
    }
    if (queryNormSquared === 0) {
      return [];
    }

    const scores = cosineScores(
      queryVector,
      this.vectors,
      this.chunks.length,
      this.dimensions,
    );
    const ranked: ScoredChunk[] = [];
    for (let index = 0; index < this.chunks.length; index += 1) {
      const offset = index * this.dimensions;
      let rowNormSquared = 0;
      for (let column = 0; column < this.dimensions; column += 1) {
        const value = this.vectors[offset + column];
        rowNormSquared += value * value;
      }
      if (rowNormSquared === 0) continue;
      ranked.push({
        chunk: this.chunks[index],
        score: scores[index],
      });
    }
    ranked.sort((a, b) => {
      if (a.score !== b.score) return b.score - a.score;
      return compareStrings(a.chunk.chunk_id, b.chunk.chunk_id);
    });
    return ranked.slice(0, topK);
  }
}

export interface BrowserDenseConfig {
  model_id: string;
  revision: string;
  dtype: string;
  query_prefix: string;
}

export type QueryEmbedder = (text: string) => Promise<Float64Array>;

interface FeatureExtractor {
  (
    text: string,
    options: { pooling: "mean"; normalize: boolean },
  ): Promise<{ data: ArrayLike<number> }>;
}

export function createQueryEmbedder(config: BrowserDenseConfig): QueryEmbedder {
  let extractorPromise: Promise<FeatureExtractor> | null = null;

  async function loadExtractor(): Promise<FeatureExtractor> {
    const { pipeline } = await import("@huggingface/transformers");
    const extractor = await pipeline("feature-extraction", config.model_id, {
      revision: config.revision,
      dtype: config.dtype as "q8" | "fp16" | "fp32",
    });
    return extractor as unknown as FeatureExtractor;
  }

  return async (text: string): Promise<Float64Array> => {
    if (typeof text !== "string") {
      throw new TypeError("text must be a string");
    }
    const normalized = normalizeText(text);
    if (!normalized) {
      return new Float64Array();
    }
    extractorPromise ??= loadExtractor();
    try {
      const extractor = await extractorPromise;
      const output = await extractor(config.query_prefix + normalized, {
        pooling: "mean",
        normalize: true,
      });
      return Float64Array.from(output.data);
    } catch (error) {
      extractorPromise = null;
      throw new Error(
        `Embedding model failed: ${error instanceof Error ? error.message : String(error)}`,
        { cause: error },
      );
    }
  };
}

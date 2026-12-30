import type { BM25Artifact, Chunk, ScoredChunk } from "./artifacts";
import { TOKENIZER_ID, tokenize } from "./tokenize";

export const DEFAULT_K1 = 1.5;
export const DEFAULT_B = 0.75;
export const DEFAULT_TOP_K = 10;

export function compareStrings(a: string, b: string): number {
  if (a < b) return -1;
  if (a > b) return 1;
  return 0;
}

export class BM25Index {
  readonly chunks: Chunk[];
  readonly k1: number;
  readonly b: number;
  readonly tokenizer = TOKENIZER_ID;
  readonly docCount: number;
  readonly docLengths: number[];
  readonly avgDocLength: number;
  readonly postings: Map<string, Array<[number, number]>>;
  readonly docFreqs: Map<string, number>;

  constructor(chunks: Chunk[], k1 = DEFAULT_K1, b = DEFAULT_B) {
    if (!Number.isFinite(k1) || k1 < 0) {
      throw new RangeError(`k1 must be a finite number >= 0, got ${k1}`);
    }
    if (!Number.isFinite(b) || b < 0 || b > 1) {
      throw new RangeError(`b must be a finite number between 0 and 1, got ${b}`);
    }
    const seen = new Set<string>();
    for (const chunk of chunks) {
      if (seen.has(chunk.chunk_id)) {
        throw new Error(`duplicate chunk_id: ${chunk.chunk_id}`);
      }
      seen.add(chunk.chunk_id);
    }

    this.chunks = chunks.map((chunk) => ({ ...chunk }));
    this.k1 = k1;
    this.b = b;
    this.docCount = chunks.length;
    this.docLengths = [];
    const termFrequencies: Array<Map<string, number>> = [];
    for (const chunk of chunks) {
      const tokens = tokenize(chunk.text);
      this.docLengths.push(tokens.length);
      const counts = new Map<string, number>();
      for (const token of tokens) {
        counts.set(token, (counts.get(token) ?? 0) + 1);
      }
      termFrequencies.push(counts);
    }
    const totalTokens = this.docLengths.reduce((sum, value) => sum + value, 0);
    this.avgDocLength = this.docCount === 0 ? 0 : totalTokens / this.docCount;

    const grouped = new Map<string, Array<[number, number]>>();
    termFrequencies.forEach((counts, docIndex) => {
      for (const term of counts.keys()) {
        const entries = grouped.get(term) ?? [];
        entries.push([docIndex, counts.get(term) as number]);
        grouped.set(term, entries);
      }
    });
    const terms = Array.from(grouped.keys()).sort(compareStrings);
    this.postings = new Map();
    this.docFreqs = new Map();
    for (const term of terms) {
      const entries = (grouped.get(term) as Array<[number, number]>).sort(
        (a, b) => a[0] - b[0],
      );
      this.postings.set(term, entries);
      this.docFreqs.set(term, entries.length);
    }
  }

  static fromArtifact(artifact: BM25Artifact, chunks: Chunk[]): BM25Index {
    if (artifact.tokenizer !== TOKENIZER_ID) {
      throw new Error(
        `BM25 tokenizer mismatch: expected ${TOKENIZER_ID}, got ${artifact.tokenizer}`,
      );
    }
    if (chunks.length !== artifact.doc_count) {
      throw new Error(
        `BM25 index has ${artifact.doc_count} documents but there are ${chunks.length} chunks`,
      );
    }
    const index = Object.create(BM25Index.prototype) as BM25Index;
    Object.assign(index, {
      chunks: chunks.map((chunk) => ({ ...chunk })),
      k1: artifact.k1,
      b: artifact.b,
      tokenizer: TOKENIZER_ID,
      docCount: artifact.doc_count,
      docLengths: [...artifact.doc_lengths],
      avgDocLength: artifact.avg_doc_length,
      postings: new Map(
        Object.entries(artifact.postings).map(([term, entries]) => [
          term,
          entries.map(([doc, frequency]) => [doc, frequency] as [number, number]),
        ]),
      ),
      docFreqs: new Map(
        Object.entries(artifact.postings).map(([term, entries]) => [
          term,
          entries.length,
        ]),
      ),
    });
    return index;
  }

  toArtifact(chunks: Chunk[]): BM25Artifact {
    const postings: Record<string, Array<[number, number]>> = {};
    for (const term of Array.from(this.postings.keys()).sort(compareStrings)) {
      postings[term] = this.postings.get(term) as Array<[number, number]>;
    }
    return {
      schema_version: 1,
      tokenizer: this.tokenizer,
      k1: this.k1,
      b: this.b,
      doc_count: this.docCount,
      avg_doc_length: this.avgDocLength,
      doc_lengths: [...this.docLengths],
      chunks: chunks.map((chunk) => ({
        chunk_id: chunk.chunk_id,
        page_path: chunk.page_path,
      })),
      postings,
    };
  }

  documentFrequency(term: string): number {
    return this.docFreqs.get(term) ?? 0;
  }

  private idf(documentFrequency: number): number {
    return Math.log(
      1 + (this.docCount - documentFrequency + 0.5) / (documentFrequency + 0.5),
    );
  }

  search(query: string, topK = DEFAULT_TOP_K): ScoredChunk[] {
    if (typeof query !== "string") {
      throw new TypeError("query must be a string");
    }
    if (!Number.isInteger(topK)) {
      throw new TypeError("top_k must be an integer");
    }
    if (topK < 0) {
      throw new RangeError(`top_k must be non-negative, got ${topK}`);
    }
    if (topK === 0 || this.docCount === 0 || this.avgDocLength === 0) {
      return [];
    }
    const queryTokens = tokenize(query);
    if (queryTokens.length === 0) {
      return [];
    }

    const scores = new Map<number, number>();
    for (const term of queryTokens) {
      const postings = this.postings.get(term);
      if (!postings || postings.length === 0) continue;
      const idf = this.idf(this.docFreqs.get(term) as number);
      for (const [docIndex, termFrequency] of postings) {
        const docLength = this.docLengths[docIndex];
        const denominator =
          termFrequency +
          this.k1 * (1 - this.b + (this.b * docLength) / this.avgDocLength);
        const contribution =
          (idf * termFrequency * (this.k1 + 1)) / denominator;
        scores.set(docIndex, (scores.get(docIndex) ?? 0) + contribution);
      }
    }

    const ranked = Array.from(scores.entries()).sort((a, b) => {
      if (a[1] !== b[1]) return b[1] - a[1];
      return compareStrings(this.chunks[a[0]].chunk_id, this.chunks[b[0]].chunk_id);
    });
    return ranked.slice(0, topK).map(([docIndex, score]) => ({
      chunk: this.chunks[docIndex],
      score,
    }));
  }
}

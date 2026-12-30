import type { ScoredChunk } from "./artifacts";
import { compareStrings } from "./bm25";

export const DEFAULT_RRF_K = 60;
export const DEFAULT_TOP_K = 20;

export interface RrfOptions {
  k?: number;
  topK?: number;
}

interface Accumulator {
  chunk: ScoredChunk["chunk"];
  score: number;
}

export function rrf(
  rankings: ReadonlyArray<ReadonlyArray<ScoredChunk>>,
  options: RrfOptions = {},
): ScoredChunk[] {
  const k = options.k ?? DEFAULT_RRF_K;
  const topK = options.topK ?? DEFAULT_TOP_K;
  if (typeof k !== "number" || !Number.isFinite(k) || k < 0) {
    throw new RangeError(`k must be a finite number >= 0, got ${k}`);
  }
  if (!Number.isInteger(topK) || topK < 0) {
    throw new RangeError(`top_k must be a non-negative integer, got ${topK}`);
  }
  if (topK === 0 || rankings.length === 0) {
    return [];
  }

  const normalized = rankings.map((ranking) => {
    const seen = new Set<string>();
    const deduped: ScoredChunk[] = [];
    for (const entry of ranking) {
      if (seen.has(entry.chunk.chunk_id)) continue;
      seen.add(entry.chunk.chunk_id);
      deduped.push(entry);
    }
    return deduped;
  });

  const accumulators = new Map<string, Accumulator>();
  for (const source of normalized) {
    source.forEach((scored, index) => {
      const rank = index + 1;
      const existing = accumulators.get(scored.chunk.chunk_id);
      if (existing) {
        existing.score += 1 / (k + rank);
      } else {
        accumulators.set(scored.chunk.chunk_id, {
          chunk: scored.chunk,
          score: 1 / (k + rank),
        });
      }
    });
  }

  return Array.from(accumulators.entries())
    .sort((a, b) => {
      if (a[1].score !== b[1].score) return b[1].score - a[1].score;
      return compareStrings(a[0], b[0]);
    })
    .slice(0, topK)
    .map(([, accumulator]) => ({
      chunk: accumulator.chunk,
      score: accumulator.score,
    }));
}

import type { ScoredChunk } from "./artifacts";
import { compareStrings } from "./bm25";

export const DEFAULT_TOP_N = 20;
export const MAX_CANDIDATES = 50;
export const MAX_SEQUENCE_LENGTH = 512;

export interface PairScorer {
  scorePairs(pairs: ReadonlyArray<readonly [string, string]>): Promise<number[]>;
}

export interface BrowserRerankerConfig {
  model_id: string;
  revision: string;
  dtype: string;
  max_sequence_length: number;
}

export async function rerank(
  query: string,
  candidates: ReadonlyArray<ScoredChunk>,
  scorer: PairScorer,
  topN = DEFAULT_TOP_N,
): Promise<ScoredChunk[]> {
  if (typeof query !== "string") {
    throw new TypeError("query must be a string");
  }
  if (!Number.isInteger(topN)) {
    throw new TypeError("top_n must be an integer");
  }
  if (topN < 0) {
    throw new RangeError(`top_n must be non-negative, got ${topN}`);
  }
  if (candidates.length > MAX_CANDIDATES) {
    throw new RangeError(
      `candidates must contain at most ${MAX_CANDIDATES} records, got ${candidates.length}`,
    );
  }
  if (topN === 0 || candidates.length === 0 || query.trim() === "") {
    return [];
  }

  const pairs = candidates.map(
    (candidate) => [query, candidate.chunk.text] as const,
  );
  const rawScores = await scorer.scorePairs(pairs);
  if (!Array.isArray(rawScores) || rawScores.length !== candidates.length) {
    throw new Error(
      `reranker returned ${Array.isArray(rawScores) ? rawScores.length : "no"} scores for ${candidates.length} candidates`,
    );
  }
  const ranked = candidates.map((candidate, index) => {
    const score = rawScores[index];
    if (typeof score !== "number" || !Number.isFinite(score)) {
      throw new Error(`reranker returned an invalid score for candidate ${index}`);
    }
    return { chunk: candidate.chunk, score };
  });
  ranked.sort((a, b) => {
    if (a.score !== b.score) return b.score - a.score;
    return compareStrings(a.chunk.chunk_id, b.chunk.chunk_id);
  });
  return ranked.slice(0, topN);
}

export function createBrowserReranker(config: BrowserRerankerConfig): PairScorer {
  let loaded: Promise<{
    tokenizer: (
      input: Array<{ text: string; text_pair: string }>,
      options: { padding: boolean; truncation: boolean; max_length: number },
    ) => unknown;
    model: (inputs: unknown) => Promise<{
      logits: { dims: number[]; data: ArrayLike<number> };
    }>;
  }> | null = null;

  async function load() {
    const { AutoTokenizer, AutoModelForSequenceClassification } = await import(
      "@huggingface/transformers"
    );
    const [tokenizer, model] = await Promise.all([
      AutoTokenizer.from_pretrained(config.model_id, {
        revision: config.revision,
      }),
      AutoModelForSequenceClassification.from_pretrained(config.model_id, {
        revision: config.revision,
        dtype: config.dtype as "q8" | "fp16" | "fp32",
      }),
    ]);
    return {
      tokenizer: tokenizer as unknown as (
        input: Array<{ text: string; text_pair: string }>,
        options: { padding: boolean; truncation: boolean; max_length: number },
      ) => unknown,
      model: model as unknown as (inputs: unknown) => Promise<{
        logits: { dims: number[]; data: ArrayLike<number> };
      }>,
    };
  }

  return {
    async scorePairs(pairs) {
      loaded ??= load();
      try {
        const { tokenizer, model } = await loaded;
        const inputs = tokenizer(
          pairs.map(([query, passage]) => ({
            text: query,
            text_pair: passage,
          })),
          {
            padding: true,
            truncation: true,
            max_length: config.max_sequence_length,
          },
        );
        const output = await model(inputs);
        const { dims, data } = output.logits;
        const columns = dims.length > 1 ? dims[1] : 1;
        if (data.length < pairs.length * columns) {
          throw new Error("reranker returned fewer logits than expected");
        }
        const scores: number[] = [];
        for (let index = 0; index < pairs.length; index += 1) {
          // Single-logit models use column 0; binary models use the first
          // logit as the positive class score.
          scores.push(Number(data[index * columns]));
        }
        return scores;
      } catch (error) {
        loaded = null;
        throw new Error(
          `Reranker model failed: ${error instanceof Error ? error.message : String(error)}`,
          { cause: error },
        );
      }
    },
  };
}

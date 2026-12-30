import { describe, expect, it, vi } from "vitest";
import type { Chunk, ScoredChunk } from "./artifacts";
import { MAX_CANDIDATES, rerank, type PairScorer } from "./rerank";

function chunk(id: string, text: string): Chunk {
  return {
    chunk_id: id,
    page_path: "docs/test.mdx",
    heading_path: ["Test"],
    text,
  };
}

const candidates: ScoredChunk[] = [
  { chunk: chunk("c1", "alpha"), score: 0.9 },
  { chunk: chunk("c2", "beta"), score: 0.8 },
  { chunk: chunk("c3", "gamma"), score: 0.7 },
];

describe("rerank", () => {
  it("reorders candidates by cross-encoder score", async () => {
    const scorer: PairScorer = {
      scorePairs: vi.fn(async (pairs) => pairs.map(() => 1)),
    };
    const hits = await rerank("query", candidates, scorer, 2);
    expect(hits.map((hit) => hit.chunk.chunk_id)).toEqual(["c1", "c2"]);
    expect(hits).toHaveLength(2);
  });

  it("uses the model scores and passes query/passage pairs", async () => {
    const scorePairs = vi.fn(async (pairs: ReadonlyArray<readonly [string, string]>) =>
      pairs.map(([, passage]) => (passage === "gamma" ? 10 : 0)),
    );
    const hits = await rerank("query", candidates, { scorePairs }, 3);
    expect(hits.map((hit) => hit.chunk.chunk_id)).toEqual(["c3", "c1", "c2"]);
    expect(scorePairs).toHaveBeenCalledWith([
      ["query", "alpha"],
      ["query", "beta"],
      ["query", "gamma"],
    ]);
  });

  it("breaks ties by chunk_id and preserves candidate identity", async () => {
    const reversed = [...candidates].reverse();
    const scorer: PairScorer = { scorePairs: async (pairs) => pairs.map(() => 1) };
    const hits = await rerank("query", reversed, scorer, 3);
    expect(hits.map((hit) => hit.chunk.chunk_id)).toEqual(["c1", "c2", "c3"]);
    expect(hits[0].chunk).toBe(reversed[2].chunk);
  });

  it("returns [] without calling the model for empty inputs", async () => {
    const scorePairs = vi.fn(async () => []);
    const scorer: PairScorer = { scorePairs };
    expect(await rerank("query", [], scorer, 5)).toEqual([]);
    expect(await rerank("   ", candidates, scorer, 5)).toEqual([]);
    expect(await rerank("query", candidates, scorer, 0)).toEqual([]);
    expect(scorePairs).not.toHaveBeenCalled();
  });

  it("validates candidates, top_n and scores", async () => {
    const scorer: PairScorer = { scorePairs: async (pairs) => pairs.map(() => 1) };
    const tooMany = Array.from({ length: MAX_CANDIDATES + 1 }, (_, index) => ({
      chunk: chunk(`c${index}`, "text"),
      score: 1,
    }));
    await expect(rerank("query", tooMany, scorer, 5)).rejects.toThrow(RangeError);
    await expect(rerank("query", candidates, scorer, -1)).rejects.toThrow(RangeError);
    await expect(rerank("query", candidates, scorer, 1.5)).rejects.toThrow(TypeError);
    await expect(
      rerank("query", candidates, { scorePairs: async () => [1] }, 3),
    ).rejects.toThrow();
    await expect(
      rerank("query", candidates, { scorePairs: async () => [1, Number.NaN, 2] }, 3),
    ).rejects.toThrow();
    await expect(
      rerank("query", candidates, { scorePairs: async () => [1, 2, 3, 4] }, 3),
    ).rejects.toThrow();
  });
});

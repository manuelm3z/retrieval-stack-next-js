import { describe, expect, it } from "vitest";
import fixture from "./fixtures/parity.json";
import type { Chunk, ScoredChunk } from "./artifacts";
import { rrf } from "./fusion";

const rrfFixture = fixture.rrf;
const chunks = rrfFixture.chunks as Chunk[];

function toScored(chunkId: string, score: number): ScoredChunk {
  const chunk = chunks.find((item) => item.chunk_id === chunkId);
  if (!chunk) throw new Error(`missing fixture chunk ${chunkId}`);
  return { chunk, score };
}

describe("RRF parity with Python", () => {
  it("fuses deduplicated rankings with matching order and scores", () => {
    const rankings = rrfFixture.rankings.map((ranking) =>
      ranking.map((entry) => toScored(entry.chunk_id, entry.score)),
    );
    const fused = rrf(rankings, { k: rrfFixture.k, topK: rrfFixture.top_k });
    expect(fused.map((hit) => hit.chunk.chunk_id)).toEqual(
      rrfFixture.expected.map((entry) => entry.chunk_id),
    );
    fused.forEach((hit, position) => {
      expect(Math.abs(hit.score - rrfFixture.expected[position].score)).toBeLessThanOrEqual(
        1e-12,
      );
    });
  });

  it("returns [] for empty rankings or top_k = 0", () => {
    expect(rrf([], { k: 60, topK: 10 })).toEqual([]);
    const ranking = [toScored("docs/a.mdx::fixed::0000", 1)];
    expect(rrf([ranking], { k: 60, topK: 0 })).toEqual([]);
  });

  it("breaks equal-score ties by chunk_id", () => {
    const a = toScored("docs/a.mdx::fixed::0000", 1);
    const b = toScored("docs/b.mdx::fixed::0000", 1);
    const fused = rrf([[b, a], [a, b]], { k: 60, topK: 5 });
    expect(fused.map((hit) => hit.chunk.chunk_id)).toEqual([
      "docs/a.mdx::fixed::0000",
      "docs/b.mdx::fixed::0000",
    ]);
  });

  it("rejects invalid k and topK", () => {
    expect(() => rrf([], { k: -1, topK: 5 })).toThrow(RangeError);
    expect(() => rrf([], { k: Number.NaN, topK: 5 })).toThrow(RangeError);
    expect(() => rrf([], { k: 60, topK: 1.5 })).toThrow(RangeError);
  });
});

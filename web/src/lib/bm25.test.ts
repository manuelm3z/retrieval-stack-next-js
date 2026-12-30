import { describe, expect, it } from "vitest";
import fixture from "./fixtures/parity.json";
import type { Chunk, ScoredChunk } from "./artifacts";
import { BM25Index, compareStrings } from "./bm25";

const bm25Fixture = fixture.bm25;
const chunks = bm25Fixture.chunks as Chunk[];

describe("BM25 parity with Python", () => {
  const index = new BM25Index(chunks, bm25Fixture.k1, bm25Fixture.b);

  it.each(bm25Fixture.queries)(
    "ranks and scores %j identically",
    ({ query, top_k, expected }) => {
      const hits = index.search(query, top_k);
      expect(hits.map((hit) => hit.chunk.chunk_id)).toEqual(
        expected.map((entry) => entry.chunk_id),
      );
      expect(hits).toHaveLength(expected.length);
      hits.forEach((hit, position) => {
        expect(
          Math.abs(hit.score - expected[position].score),
        ).toBeLessThanOrEqual(1e-9);
      });
    },
  );

  it("round-trips through the artifact form", () => {
    const artifact = index.toArtifact(chunks);
    const restored = BM25Index.fromArtifact(artifact, chunks);
    const original = index.search("install next.js", 5);
    const roundTripped = restored.search("install next.js", 5);
    expect(roundTripped.map((hit) => hit.chunk.chunk_id)).toEqual(
      original.map((hit) => hit.chunk.chunk_id),
    );
    roundTripped.forEach((hit, position) => {
      expect(hit.score).toBeCloseTo(original[position].score, 12);
    });
  });

  it("breaks ties by chunk_id regardless of input order", () => {
    const reversed = [...chunks].reverse();
    const other = new BM25Index(reversed, bm25Fixture.k1, bm25Fixture.b);
    const hits = other.search("omega", 5);
    expect(hits.map((hit) => hit.chunk.chunk_id)).toEqual([
      "docs/e.mdx::fixed::0000",
      "docs/f.mdx::fixed::0000",
    ]);
  });

  it("returns [] for empty queries, top_k = 0 and empty indexes", () => {
    expect(index.search("", 5)).toEqual([]);
    expect(index.search("install", 0)).toEqual([]);
    expect(new BM25Index([]).search("install", 5)).toEqual([]);
  });

  it("rejects invalid input", () => {
    expect(() => index.search("install", -1)).toThrow(RangeError);
    expect(() => index.search("install", 1.5)).toThrow(TypeError);
    expect(() => index.search(1 as unknown as string)).toThrow(TypeError);
    expect(() => new BM25Index(chunks, -1, 0.75)).toThrow(RangeError);
    expect(() => new BM25Index(chunks, 1.5, 2)).toThrow(RangeError);
  });

  it("compares chunk ids by code unit order", () => {
    expect(compareStrings("a", "b")).toBe(-1);
    expect(compareStrings("b", "a")).toBe(1);
    expect(compareStrings("a", "a")).toBe(0);
  });

  it("keeps candidate identity from the chunk records", () => {
    const hits: ScoredChunk[] = index.search("routing", 5);
    expect(hits[0].chunk.chunk_id).toBe("docs/c.mdx::fixed::0000");
    expect(hits[0].chunk.page_path).toBe("docs/c.mdx");
  });
});

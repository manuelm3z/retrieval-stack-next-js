import { describe, expect, it } from "vitest";
import fixture from "./fixtures/parity.json";
import type { Chunk } from "./artifacts";
import { DenseIndex, decodeFloat32Base64, normalizeText } from "./dense";

const denseFixture = fixture.dense;
const chunks = denseFixture.chunks as Chunk[];
const dimensions = 4;

function flattenVectors(rows: number[][]): Float32Array {
  const values = new Float32Array(rows.length * dimensions);
  rows.forEach((row, rowIndex) => {
    row.forEach((value, columnIndex) => {
      values[rowIndex * dimensions + columnIndex] = value;
    });
  });
  return values;
}

describe("dense retrieval parity with Python", () => {
  const index = new DenseIndex(chunks, flattenVectors(denseFixture.vectors), dimensions);

  it.each(denseFixture.queries)(
    "returns the same top-k for vector $query_vector",
    ({ query_vector, top_k, expected }) => {
      const hits = index.search(query_vector, top_k);
      expect(hits.map((hit) => hit.chunk.chunk_id)).toEqual(
        expected.map((entry) => entry.chunk_id),
      );
      hits.forEach((hit, position) => {
        expect(Math.abs(hit.score - expected[position].score)).toBeLessThanOrEqual(
          denseFixture.tolerance,
        );
      });
    },
  );

  it("tie-breaks equal scores by chunk_id", () => {
    const hits = index.search([0, 1, 0, 0], 3);
    expect(hits.slice(0, 2).map((hit) => hit.chunk.chunk_id)).toEqual([
      "docs/d1.mdx::fixed::0000",
      "docs/d2.mdx::fixed::0000",
    ]);
    expect(hits[0].score).toBeCloseTo(hits[1].score, 6);
  });

  it("returns [] for zero queries, blank text and top_k = 0", () => {
    expect(index.search([0, 0, 0, 0], 3)).toEqual([]);
    expect(index.search([1, 0, 0, 0], 0)).toEqual([]);
  });

  it("decodes little-endian float32 base64", () => {
    const raw = new Uint8Array(8);
    const view = new DataView(raw.buffer);
    view.setFloat32(0, 1.5, true);
    view.setFloat32(4, -2.25, true);
    let binary = "";
    for (const byte of raw) binary += String.fromCharCode(byte);
    const decoded = decodeFloat32Base64(btoa(binary), 2, 1);
    expect(Array.from(decoded)).toEqual([1.5, -2.25]);
  });

  it("rejects malformed base64 and wrong vector sizes", () => {
    expect(() => decodeFloat32Base64("AAAA", 2, 2)).toThrow();
    expect(() => decodeFloat32Base64("***", 1, 1)).toThrow();
    expect(() => index.search([1, 0], 3)).toThrow(RangeError);
    expect(() => index.search([1, 0, 0, 0], -1)).toThrow(RangeError);
  });

  it("normalizes text with NFKC and collapsed whitespace", () => {
    expect(normalizeText("  ¿Cómo   estás?  ")).toBe("¿Cómo estás?");
    expect(normalizeText("ﬁle")).toBe("file");
  });

  it("rejects invalid constructor input", () => {
    expect(() => new DenseIndex(chunks, new Float32Array(3), 4)).toThrow();
    expect(() => new DenseIndex(chunks, new Float32Array(0), 0)).toThrow(RangeError);
  });
});

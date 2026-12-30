import { describe, expect, it } from "vitest";
import fixture from "./fixtures/parity.json";
import { normalizeToken, tokenize } from "./tokenize";

describe("tokenize parity with Python", () => {
  it.each(fixture.tokenize.cases)(
    "tokenizes %j",
    ({ input, tokens }) => {
      expect(tokenize(input)).toEqual(tokens);
    },
  );

  it("normalizes with NFKC and lowercasing", () => {
    expect(normalizeToken("ﬁle")).toBe("file");
    expect(normalizeToken("CAFÉ")).toBe("café");
  });

  it("handles empty and punctuation-only text", () => {
    expect(tokenize("")).toEqual([]);
    expect(tokenize("... --- ...")).toEqual([]);
  });

  it("rejects non-string input", () => {
    expect(() => tokenize(123 as unknown as string)).toThrow(TypeError);
  });
});

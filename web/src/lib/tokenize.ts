export const TOKENIZER_ID = "nfkc-lower-alnum";

const ALNUM = /[\p{L}\p{N}]/u;
const MARK = /\p{M}/u;

export function normalizeToken(raw: string): string {
  return raw.normalize("NFKC").toLowerCase();
}

export function tokenize(text: string): string[] {
  if (typeof text !== "string") {
    throw new TypeError("text must be a string");
  }
  const tokens: string[] = [];
  let current = "";
  let inToken = false;
  for (const char of text) {
    if (ALNUM.test(char)) {
      current += char;
      inToken = true;
    } else if (inToken && MARK.test(char)) {
      // Combining marks stay attached to the token they modify, matching the
      // Python tokenizer's offset loop.
      current += char;
    } else if (inToken) {
      tokens.push(normalizeToken(current));
      current = "";
      inToken = false;
    }
  }
  if (inToken) {
    tokens.push(normalizeToken(current));
  }
  return tokens;
}

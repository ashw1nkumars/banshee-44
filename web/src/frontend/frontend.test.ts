import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { splitChunks } from "./chunks";
import fixtures from "./fixtures.json";
import { G2P, parseCmudict } from "./g2p";
import { normalize } from "./normalize";
import * as numbers from "./numbers";
import { SYMBOLS, encode } from "./symbols";

// The same dictionary excerpt the Python tests use, so both sides see identical words.
const dictionary = parseCmudict(
  readFileSync(new URL("../../../tests/fixtures/cmudict_excerpt.dict", import.meta.url), "utf8"),
);
const g2p = new G2P(dictionary);

describe("parity with the Python frontend", () => {
  it.each(fixtures.cases.map((c, i) => [i, c] as const))("case %i normalizes alike", (_i, c) => {
    expect(normalize(c.text)).toBe(c.normalized);
  });

  it.each(fixtures.cases.map((c, i) => [i, c] as const))("case %i splits alike", (_i, c) => {
    expect(splitChunks(c.text)).toEqual(c.chunks);
  });

  it.each(fixtures.cases.map((c, i) => [i, c] as const))("case %i phonemizes alike", (_i, c) => {
    expect(g2p.phonemize(c.text)).toEqual(c.tokens);
  });

  it("breaks long sentences at the same commas with a small limit", () => {
    expect(splitChunks(fixtures.cases[19].text, 60)).toEqual(fixtures.short_chunks);
  });
});

describe("pieces", () => {
  it("spells numbers", () => {
    expect(numbers.cardinal(1204)).toBe("one thousand two hundred four");
    expect(numbers.ordinal(21)).toBe("twenty first");
    expect(numbers.year(1905)).toBe("nineteen oh five");
    expect(() => numbers.cardinal(10 ** 15)).toThrow(RangeError);
  });

  it("only uses known symbols", () => {
    const ids = encode(g2p.phonemize("Quick brown foxes jumped over 13 lazy frogs."));
    expect(ids.every((id) => id >= 0 && id < SYMBOLS.length)).toBe(true);
    expect(SYMBOLS[0]).toBe("<pad>");
  });

  it("handles words that collide with object properties", () => {
    expect(normalize("constructor. __proto__.")).toBe("constructor. proto.");
    expect(g2p.word("constructor").length).toBeGreaterThan(0);
  });

  it("returns nothing for text without letters", () => {
    expect(splitChunks("### ...")).toEqual([]);
  });
});

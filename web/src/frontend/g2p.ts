// Grapheme to phoneme: dictionary lookup with rule based fallback. Mirrors banshee44/text/g2p.py.

import { normalize } from "./normalize";
import { PHONEMES, PUNCTUATION, SPACE } from "./symbols";

export type Dictionary = Map<string, string[]>;

const VOWEL_LETTERS = new Set("aeiouy");

// Longest match first, same order as the Python table.
const MULTI: [string, string[]][] = [
  ["tch", ["CH"]],
  ["igh", ["AY"]],
  ["ough", ["AH", "F"]],
  ["th", ["TH"]],
  ["sh", ["SH"]],
  ["ch", ["CH"]],
  ["ph", ["F"]],
  ["ck", ["K"]],
  ["ng", ["NG"]],
  ["wh", ["W"]],
  ["qu", ["K", "W"]],
  ["kn", ["N"]],
  ["wr", ["R"]],
  ["gh", []],
  ["ee", ["IY"]],
  ["ea", ["IY"]],
  ["oo", ["UW"]],
  ["ai", ["EY"]],
  ["ay", ["EY"]],
  ["oa", ["OW"]],
  ["ou", ["AW"]],
  ["ow", ["OW"]],
  ["oi", ["OY"]],
  ["oy", ["OY"]],
  ["au", ["AO"]],
  ["aw", ["AO"]],
  ["ie", ["IY"]],
  ["ue", ["UW"]],
];

const SINGLE: Record<string, string[]> = {
  a: ["AE"], b: ["B"], c: ["K"], d: ["D"], e: ["EH"], f: ["F"], g: ["G"], h: ["HH"],
  i: ["IH"], j: ["JH"], k: ["K"], l: ["L"], m: ["M"], n: ["N"], o: ["AA"], p: ["P"],
  q: ["K"], r: ["R"], s: ["S"], t: ["T"], u: ["AH"], v: ["V"], w: ["W"], x: ["K", "S"],
  y: ["Y"], z: ["Z"],
}; // prettier-ignore

const LONG: Record<string, string> = { a: "EY", e: "IY", i: "AY", o: "OW", u: "UW" };
const PHONEME_SET = new Set(PHONEMES);

/** Parse CMUdict text into word -> phonemes, keeping the first pronunciation. */
export function parseCmudict(text: string): Dictionary {
  const entries: Dictionary = new Map();
  for (const raw of text.split("\n")) {
    const line = raw.split("#", 1)[0].trim();
    if (!line || line.startsWith(";;;")) continue;
    const match = /^([^\s(]+)(?:\(\d+\))?\s+(.+)$/.exec(line);
    if (!match) continue;
    const word = match[1].toLowerCase();
    if (!entries.has(word)) entries.set(word, match[2].split(/\s+/));
  }
  return entries;
}

function assignStress(phones: string[]): string[] {
  let seen = false;
  return phones.map((phone) => {
    if (PHONEME_SET.has(phone + "0")) {
      const out = phone + (seen ? "0" : "1");
      seen = true;
      return out;
    }
    return phone;
  });
}

function spellByRule(word: string): string[] {
  const phones: string[] = [];
  let i = 0;
  while (i < word.length) {
    const rest = word.slice(i);
    const ch = word[i];
    if (ch in LONG && rest.length === 3 && !VOWEL_LETTERS.has(rest[1]) && rest[2] === "e") {
      phones.push(LONG[ch], SINGLE[rest[1]][0]);
      break;
    }
    if (ch === "e" && rest === "e" && i > 1) break;
    const hit = MULTI.find(([letters]) => rest.startsWith(letters));
    if (hit) {
      phones.push(...hit[1]);
      i += hit[0].length;
      continue;
    }
    const next = i + 1 < word.length ? word[i + 1] : "";
    if (ch === "c" && "eiy".includes(next) && next) phones.push("S");
    else if (ch === "g" && "eiy".includes(next) && next) phones.push("JH");
    else phones.push(...(SINGLE[ch] ?? []));
    i += 1;
  }
  return assignStress(phones);
}

const VOICELESS = new Set(["P", "T", "K", "F", "TH"]);

function withSuffix(stem: string[]): string[] {
  return [...stem, VOICELESS.has(stem[stem.length - 1]) ? "S" : "Z"];
}

export class G2P {
  constructor(private dictionary: Dictionary) {}

  word(input: string): string[] {
    const word = input.toLowerCase().replace(/^'+|'+$/g, "");
    const direct = this.dictionary.get(word);
    if (direct) return [...direct];
    if (word.endsWith("'s")) {
      const stem = this.dictionary.get(word.slice(0, -2));
      if (stem) return withSuffix(stem);
    }
    if (word.endsWith("s") && word.length > 2) {
      const stem = this.dictionary.get(word.slice(0, -1));
      if (stem) return withSuffix(stem);
    }
    return spellByRule(word.replaceAll("'", ""));
  }

  /** Text to a flat symbol list: phonemes, punctuation and a space between words. */
  phonemize(text: string): string[] {
    const tokens: string[] = [];
    for (const piece of normalize(text).match(/[a-z']+|[,.?!]/g) ?? []) {
      if (PUNCTUATION.includes(piece)) {
        tokens.push(piece);
        continue;
      }
      if (tokens.length) tokens.push(SPACE);
      tokens.push(...this.word(piece));
    }
    return tokens;
  }
}

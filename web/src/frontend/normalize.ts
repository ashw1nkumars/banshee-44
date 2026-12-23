// Text normalizer. Mirrors banshee44/text/normalize.py step by step so both produce the same
// words; the parity test compares them on a shared fixture list.

import * as numbers from "./numbers";

const ABBREVIATIONS: Record<string, string> = {
  mr: "mister",
  mrs: "missus",
  ms: "miss",
  dr: "doctor",
  prof: "professor",
  st: "saint",
  jr: "junior",
  sr: "senior",
  gen: "general",
  col: "colonel",
  capt: "captain",
  lt: "lieutenant",
  sgt: "sergeant",
  rev: "reverend",
  hon: "honorable",
  mt: "mount",
  etc: "et cetera",
  vs: "versus",
  approx: "approximately",
};

const CURRENCY: Record<string, [string, string]> = {
  $: ["dollar", "cent"],
  "\u00a3": ["pound", "penny"],
  "\u20ac": ["euro", "cent"],
};
const CURRENCY_PLURAL: Record<string, string> = { penny: "pence" };

const NUM = String.raw`(?:\d{1,3}(?:,\d{3})+|\d+)`;
const RE_CURRENCY = new RegExp(
  String.raw`([$\u00a3\u20ac])(${NUM})(?:\.(\d{1,2}))?(?:\s?(million|billion|thousand))?`,
  "g",
);
const RE_PERCENT = new RegExp(String.raw`(${NUM}(?:\.\d+)?)\s?%`, "g");
const RE_ORDINAL = /\b(\d+)(?:st|nd|rd|th)\b/gi;
const RE_DECIMAL = new RegExp(String.raw`\b(${NUM})\.(\d+)\b`, "g");
const RE_NUMBER = new RegExp(String.raw`\b${NUM}\b`, "g");
const RE_ABBREV = /\b([A-Za-z]+)\.(?=\s|$)/g;
const RE_NEGATIVE = /(?<![\w.])-(?=\d)/g;

const PUNCT_MAP: Record<string, string> = {
  "\u2018": "'",
  "\u2019": "'",
  "\u201c": '"',
  "\u201d": '"',
  "\u2013": "-",
  "\u2014": "-",
  "\u2026": ".",
  ";": ",",
  ":": ",",
  "(": ",",
  ")": ",",
  "[": ",",
  "]": ",",
  "/": " ",
};

const MAX_DIGITS = 15; // longer numbers are read digit by digit

const stripCommas = (text: string) => text.replaceAll(",", "");

function spell(text: string): string {
  const d = stripCommas(text);
  return d.length > MAX_DIGITS ? numbers.digits(d) : numbers.cardinal(Number(d));
}

function count(text: string): number {
  const d = stripCommas(text);
  return d.length <= MAX_DIGITS ? Number(d) : 10 ** MAX_DIGITS;
}

function plural(unit: string, n: number): string {
  return n === 1 ? unit : (CURRENCY_PLURAL[unit] ?? unit + "s");
}

function currency(_m: string, symbol: string, amount: string, cents?: string, scale?: string) {
  const [major, minor] = CURRENCY[symbol];
  if (scale) return `${spell(amount)} ${scale} ${plural(major, 2)}`;
  const parts: string[] = [];
  if (count(amount) || !cents) parts.push(`${spell(amount)} ${plural(major, count(amount))}`);
  if (cents) {
    const value = Number(cents.padEnd(2, "0"));
    if (value) parts.push(`${numbers.cardinal(value)} ${plural(minor, value)}`);
  }
  if (parts.length === 0) return `zero ${plural(major, 0)}`;
  return parts.join(" and ");
}

function percent(_m: string, value: string) {
  const dot = value.indexOf(".");
  const whole = dot < 0 ? value : value.slice(0, dot);
  const spoken =
    dot < 0 ? spell(whole) : `${spell(whole)} point ${numbers.digits(value.slice(dot + 1))}`;
  return `${spoken} percent`;
}

function ordinal(_m: string, d: string) {
  return d.length > MAX_DIGITS ? spell(d) : numbers.ordinal(Number(d));
}

function decimal(_m: string, whole: string, fraction: string) {
  return `${spell(whole)} point ${numbers.digits(fraction)}`;
}

function plainNumber(text: string) {
  if (text.length === 4 && Number(text) >= 1100 && Number(text) <= 2099) {
    return numbers.year(Number(text));
  }
  return spell(text);
}

function abbreviation(match: string, word: string) {
  const key = word.toLowerCase();
  return Object.hasOwn(ABBREVIATIONS, key) ? ABBREVIATIONS[key] : match;
}

export function normalize(input: string): string {
  let text = [...input].map((ch) => PUNCT_MAP[ch] ?? ch).join("");
  text = text.replace(RE_CURRENCY, currency);
  text = text.replace(RE_PERCENT, percent);
  text = text.replace(RE_ORDINAL, ordinal);
  text = text.replace(RE_NEGATIVE, "minus ");
  text = text.replace(RE_DECIMAL, decimal);
  text = text.replace(RE_NUMBER, plainNumber);
  text = text.replace(RE_ABBREV, abbreviation);
  text = text.toLowerCase().replaceAll("&", " and ");
  text = text.replace(/[^a-z' ,.?!-]/g, " ");
  text = text.replace(/(?<![a-z])'|'(?![a-z])/g, " ");
  text = text.replaceAll("-", " ");
  text = text.replace(/\s+([,.?!])/g, "$1");
  text = text.replace(/([,.?!])(?:\s*[,.?!])+/g, "$1");
  text = text.replace(/([,.?!])(?=[a-z])/g, "$1 ");
  return text.replace(/\s+/g, " ").replace(/^[ ,]+|[ ,]+$/g, "");
}

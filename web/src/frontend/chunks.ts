import { normalize } from "./normalize";

export const MAX_CHUNK_CHARS = 220;

/** Normalise text and split it into sentences, breaking long ones at commas. Mirrors synth.py. */
export function splitChunks(text: string, maxChars = MAX_CHUNK_CHARS): string[] {
  const chunks: string[] = [];
  for (const raw of normalize(text).split(/(?<=[.?!])\s+/)) {
    const sentence = raw.trim();
    if (!sentence) continue;
    let current = "";
    for (const piece of sentence.split(/(?<=,)\s+/)) {
      if (current && current.length + piece.length + 1 > maxChars) {
        chunks.push(current);
        current = piece;
      } else {
        current = `${current} ${piece}`.trim();
      }
    }
    chunks.push(current);
  }
  return chunks.filter((c) => /[a-z]/.test(c));
}

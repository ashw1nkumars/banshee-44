// The phoneme inventory. Mirrors banshee44/text/symbols.py.

export const PAD = "<pad>";
export const SPACE = " ";
export const PUNCTUATION = [",", ".", "?", "!"];

const CONSONANTS = "B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".split(" ");
const VOWELS = "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split(" ");

export const PHONEMES = [...CONSONANTS, ...VOWELS.flatMap((v) => ["0", "1", "2"].map((s) => v + s))];
export const SYMBOLS = [PAD, SPACE, ...PUNCTUATION, ...PHONEMES];

const INDEX = new Map(SYMBOLS.map((symbol, i) => [symbol, i]));

export function encode(tokens: string[]): number[] {
  return tokens.map((token) => {
    const id = INDEX.get(token);
    if (id === undefined) throw new Error(`unknown symbol ${token}`);
    return id;
  });
}

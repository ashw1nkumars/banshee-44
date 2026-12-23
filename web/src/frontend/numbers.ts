// Spell numbers as English words. Mirrors banshee44/text/numbers.py.

const ONES = (
  "zero one two three four five six seven eight nine ten eleven twelve thirteen " +
  "fourteen fifteen sixteen seventeen eighteen nineteen"
).split(" ");
const TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split(" ");
const SCALES = ["", "thousand", "million", "billion", "trillion"];

const ORDINAL_IRREGULAR: Record<string, string> = {
  one: "first",
  two: "second",
  three: "third",
  five: "fifth",
  eight: "eighth",
  nine: "ninth",
  twelve: "twelfth",
};

function belowThousand(n: number): string[] {
  const words: string[] = [];
  const hundreds = Math.floor(n / 100);
  const rest = n % 100;
  if (hundreds) words.push(ONES[hundreds], "hundred");
  if (rest >= 20) {
    words.push(TENS[Math.floor(rest / 10)]);
    if (rest % 10) words.push(ONES[rest % 10]);
  } else if (rest || words.length === 0) {
    words.push(ONES[rest]);
  }
  return words;
}

export function cardinal(n: number): string {
  if (n < 0) return "minus " + cardinal(-n);
  if (n === 0) return "zero";
  const groups: number[] = [];
  while (n > 0) {
    groups.push(n % 1000);
    n = Math.floor(n / 1000);
  }
  if (groups.length > SCALES.length) throw new RangeError("number too large to spell");
  const words: string[] = [];
  for (let i = groups.length - 1; i >= 0; i--) {
    if (groups[i]) {
      words.push(...belowThousand(groups[i]));
      if (SCALES[i]) words.push(SCALES[i]);
    }
  }
  return words.join(" ");
}

export function ordinal(n: number): string {
  const words = cardinal(n).split(" ");
  const last = words[words.length - 1];
  if (last in ORDINAL_IRREGULAR) words[words.length - 1] = ORDINAL_IRREGULAR[last];
  else if (last.endsWith("y")) words[words.length - 1] = last.slice(0, -1) + "ieth";
  else words[words.length - 1] = last + "th";
  return words.join(" ");
}

export function year(n: number): string {
  if (n >= 2000 && n <= 2009) return cardinal(n);
  const high = Math.floor(n / 100);
  const low = n % 100;
  if (low === 0) return `${cardinal(high)} hundred`;
  if (low < 10) return `${cardinal(high)} oh ${cardinal(low)}`;
  return `${cardinal(high)} ${cardinal(low)}`;
}

export function digits(text: string): string {
  return [...text].map((ch) => ONES[Number(ch)]).join(" ");
}

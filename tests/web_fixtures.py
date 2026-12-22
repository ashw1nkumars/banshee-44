"""Reference outputs of the Python text frontend, checked by the TypeScript port's tests.

Regenerate with `uv run python -m tests.web_fixtures` after changing the frontend.
"""

import json
from pathlib import Path

import numpy as np

from banshee44.export import expand
from banshee44.synth import split_chunks
from banshee44.text import G2P, load_cmudict, normalize

ROOT = Path(__file__).parent
DICT = ROOT / "fixtures" / "cmudict_excerpt.dict"
OUT = ROOT.parent / "web" / "src" / "frontend" / "fixtures.json"

SENTENCES = [
    "Hello, world!",
    "The cat said hello to the dog.",
    "Dr. Smith has 2 cats and 13 dogs.",
    "Mr. and Mrs. Jones paid $5 for it.",
    "It cost $1.50, or maybe \u00a31.01, or \u20ac3 million.",
    "$0.00 and $0 and $2.05 and $1,250,000.",
    "Born on the 21st of May, 1999; died in 2024.",
    "In 1905, 1900 and 2009 things happened.",
    "Pi is 3.14 and grew 2.5% while up 50%.",
    "It is -4 degrees, not - 4 degrees.",
    "I have 5, you have 6, they have 1,2,3.",
    "The 1st, 2nd, 3rd, 4th, 12th, 20th and 103rd.",
    "1000000000000000 and 123456789012345678 are huge.",
    "Rock & roll, and etc. and vs. approx. things.",
    "He said: \"wait; (really)\" -- ok... fine?!",
    "Don't 'quote' it's what's the dogs' cats'.",
    "Caf\u00e9 na\u00efve \u00fcber \u2014 weird \u201csmart quotes\u201d \u2018here\u2019.",
    "Tabs\tand   lots   of   space\n\nand newlines.",
    "Why? Because! Really... Yes.",
    "A very long sentence, with many clauses, " + ", ".join(["one two three four five"] * 14) + ".",
    "blorptastic flibbertigibbet quizzically",
    "ship make night city cat cats dogs smiths Smith's",
    "thought through rough though bough",
    "knight wrote phone queen church match judge giant gym",
    "coffee read road boil toy cause law pie blue",
    "he the me she be",
    "###   ...   ",
    "",
    "x",
    "Mt. Everest, St. Louis and Gen. Smith met Lt. Jones.",
    "The constructor. The toString. The __proto__. hasOwnProperty.",
    "Call 555-1234 at 10:30 on 4/5.",
    "Prof. A. B. Smith Jr. and Sr.",
]


def build() -> dict:
    g2p = G2P(load_cmudict(DICT))
    cases = [
        {
            "text": text,
            "normalized": normalize(text),
            "chunks": split_chunks(text),
            "tokens": g2p(text),
        }
        for text in SENTENCES
    ]
    means = np.arange(12, dtype=np.float32).reshape(3, 4) / 7
    frames, phase = expand(means, np.array([2.0, 1.0, 3.0]))
    return {
        "cases": cases,
        "short_chunks": split_chunks(SENTENCES[19], 60),
        "expand": {
            "means": means.tolist(),
            "durations": [2, 1, 3],
            "frames": frames.tolist(),
            "phase": phase.tolist(),
        },
    }


def main() -> None:
    OUT.write_text(json.dumps(build(), indent=1, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()

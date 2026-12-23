"""Grapheme to phoneme conversion: CMUdict lookup with a rule based fallback."""

import re
from pathlib import Path

from banshee44.text.normalize import normalize
from banshee44.text.symbols import PHONEMES, PUNCTUATION, SPACE

_VOWEL_LETTERS = set("aeiouy")

# Longest match first. Each rule maps a letter group to phonemes without stress.
_MULTI = (
    ("tch", ["CH"]),
    ("igh", ["AY"]),
    ("ough", ["AH", "F"]),
    ("th", ["TH"]),
    ("sh", ["SH"]),
    ("ch", ["CH"]),
    ("ph", ["F"]),
    ("ck", ["K"]),
    ("ng", ["NG"]),
    ("wh", ["W"]),
    ("qu", ["K", "W"]),
    ("kn", ["N"]),
    ("wr", ["R"]),
    ("gh", []),
    ("ee", ["IY"]),
    ("ea", ["IY"]),
    ("oo", ["UW"]),
    ("ai", ["EY"]),
    ("ay", ["EY"]),
    ("oa", ["OW"]),
    ("ou", ["AW"]),
    ("ow", ["OW"]),
    ("oi", ["OY"]),
    ("oy", ["OY"]),
    ("au", ["AO"]),
    ("aw", ["AO"]),
    ("ie", ["IY"]),
    ("ue", ["UW"]),
)

_SINGLE = {
    "a": ["AE"],
    "b": ["B"],
    "c": ["K"],
    "d": ["D"],
    "e": ["EH"],
    "f": ["F"],
    "g": ["G"],
    "h": ["HH"],
    "i": ["IH"],
    "j": ["JH"],
    "k": ["K"],
    "l": ["L"],
    "m": ["M"],
    "n": ["N"],
    "o": ["AA"],
    "p": ["P"],
    "q": ["K"],
    "r": ["R"],
    "s": ["S"],
    "t": ["T"],
    "u": ["AH"],
    "v": ["V"],
    "w": ["W"],
    "x": ["K", "S"],
    "y": ["Y"],
    "z": ["Z"],
}

# Long vowel readings used by the silent e rule (vowel, consonant, final e).
_LONG = {"a": "EY", "e": "IY", "i": "AY", "o": "OW", "u": "UW"}

_ENTRY = re.compile(r"^(?P<word>[^\s(]+)(?:\(\d+\))?\s+(?P<phones>.+)$")


def load_cmudict(path: str | Path) -> dict[str, list[str]]:
    """Read a CMUdict file into word -> phonemes, keeping the first pronunciation."""
    entries: dict[str, list[str]] = {}
    with open(path, encoding="latin-1") as handle:
        for line in handle:
            line = line.split("#", 1)[0].strip()  # some entries end with a "# note" comment
            if line.startswith(";;;") or not line:
                continue
            match = _ENTRY.match(line)
            if match is None:
                continue
            word = match.group("word").lower()
            if word not in entries:
                entries[word] = match.group("phones").split()
    return entries


def _spell_by_rule(word: str) -> list[str]:
    phones: list[str] = []
    i = 0
    while i < len(word):
        rest = word[i:]
        ch = word[i]
        # A vowel, one consonant, then a final e: long vowel, e is silent.
        if ch in _LONG and len(rest) == 3 and rest[1] not in _VOWEL_LETTERS and rest[2] == "e":
            phones += [_LONG[ch], _SINGLE[rest[1]][0]]
            break
        if ch == "e" and rest == "e" and i > 1:
            break
        for letters, mapped in _MULTI:
            if rest.startswith(letters):
                phones += mapped
                i += len(letters)
                break
        else:
            nxt = word[i + 1] if i + 1 < len(word) else ""
            if ch == "c" and nxt in ("e", "i", "y"):
                phones.append("S")
            elif ch == "g" and nxt in ("e", "i", "y"):
                phones.append("JH")
            else:
                phones += _SINGLE.get(ch, [])
            i += 1
    return _assign_stress(phones)


def _assign_stress(phones: list[str]) -> list[str]:
    stressed: list[str] = []
    first_vowel_seen = False
    for phone in phones:
        if phone + "0" in PHONEMES:
            stressed.append(phone + ("0" if first_vowel_seen else "1"))
            first_vowel_seen = True
        else:
            stressed.append(phone)
    return stressed


class G2P:
    """Convert text to a flat list of symbols from `banshee44.text.symbols`."""

    def __init__(self, cmudict: dict[str, list[str]]):
        self._dict = cmudict

    def word(self, word: str) -> list[str]:
        word = word.lower().strip("'")
        if word in self._dict:
            return list(self._dict[word])
        if word.endswith("'s") and word[:-2] in self._dict:
            return self._with_suffix(self._dict[word[:-2]])
        if word.endswith("s") and len(word) > 2 and word[:-1] in self._dict:
            return self._with_suffix(self._dict[word[:-1]])
        return _spell_by_rule(word.replace("'", ""))

    @staticmethod
    def _with_suffix(stem: list[str]) -> list[str]:
        # Voiceless endings take S, everything else takes Z.
        voiceless = {"P", "T", "K", "F", "TH"}
        return [*stem, "S" if stem[-1] in voiceless else "Z"]

    def __call__(self, text: str) -> list[str]:
        tokens: list[str] = []
        for piece in re.findall(r"[a-z']+|[,.?!]", normalize(text)):
            if piece in PUNCTUATION:
                tokens.append(piece)
                continue
            if tokens:
                tokens.append(SPACE)
            tokens += self.word(piece)
        return tokens

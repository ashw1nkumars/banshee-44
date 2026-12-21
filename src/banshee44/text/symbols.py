"""The phoneme inventory: ARPAbet with stress, punctuation and a word boundary token."""

PAD = "<pad>"
SPACE = " "
PUNCTUATION = (",", ".", "?", "!")

_CONSONANTS = "B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".split()
_VOWELS = "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split()

PHONEMES = tuple(_CONSONANTS) + tuple(f"{v}{s}" for v in _VOWELS for s in "012")
SYMBOLS = (PAD, SPACE, *PUNCTUATION, *PHONEMES)

_INDEX = {symbol: i for i, symbol in enumerate(SYMBOLS)}


def encode(tokens: list[str]) -> list[int]:
    """Map symbols to ids. Unknown symbols raise KeyError so data bugs surface early."""
    return [_INDEX[token] for token in tokens]


def decode(ids: list[int]) -> list[str]:
    return [SYMBOLS[i] for i in ids]

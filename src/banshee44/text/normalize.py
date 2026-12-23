"""Turn raw English text into lowercase words and a small set of punctuation marks."""

import re

from banshee44.text import numbers

_ABBREVIATIONS = {
    "mr": "mister",
    "mrs": "missus",
    "ms": "miss",
    "dr": "doctor",
    "prof": "professor",
    "st": "saint",
    "jr": "junior",
    "sr": "senior",
    "gen": "general",
    "col": "colonel",
    "capt": "captain",
    "lt": "lieutenant",
    "sgt": "sergeant",
    "rev": "reverend",
    "hon": "honorable",
    "mt": "mount",
    "etc": "et cetera",
    "vs": "versus",
    "approx": "approximately",
}

_CURRENCY = {"$": ("dollar", "cent"), "\u00a3": ("pound", "penny"), "\u20ac": ("euro", "cent")}
_CURRENCY_PLURAL = {"penny": "pence"}

_RE_CURRENCY = re.compile(
    r"([$\u00a3\u20ac])(\d[\d,]*)(?:\.(\d{1,2}))?(?:\s?(million|billion|thousand))?"
)
_RE_PERCENT = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s?%")
_RE_ORDINAL = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b", re.IGNORECASE)
_RE_DECIMAL = re.compile(r"\b(\d[\d,]*)\.(\d+)\b")
_RE_NUMBER = re.compile(r"\b\d[\d,]*\b")
_RE_ABBREV = re.compile(r"\b([A-Za-z]+)\.(?=\s|$)")
_RE_NEGATIVE = re.compile(r"(?<![\w.])-(?=\d)")

_PUNCT_MAP = str.maketrans(
    {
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
    }
)


def _to_int(text: str) -> int:
    return int(text.replace(",", ""))


def _plural(unit: str, count: int) -> str:
    if count == 1:
        return unit
    return _CURRENCY_PLURAL.get(unit, unit + "s")


def _currency(match: re.Match[str]) -> str:
    major, minor = _CURRENCY[match.group(1)]
    amount = _to_int(match.group(2))
    cents = match.group(3)
    scale = match.group(4)
    if scale:
        return f"{numbers.cardinal(amount)} {scale} {_plural(major, 2)}"
    parts = []
    if amount or not cents:
        parts.append(f"{numbers.cardinal(amount)} {_plural(major, amount)}")
    if cents:
        value = int(cents.ljust(2, "0"))
        if value:
            parts.append(f"{numbers.cardinal(value)} {_plural(minor, value)}")
    return " and ".join(parts) if len(parts) == 2 else parts[0]


def _decimal(match: re.Match[str]) -> str:
    whole = numbers.cardinal(_to_int(match.group(1)))
    return f"{whole} point {numbers.digits(match.group(2))}"


def _percent(match: re.Match[str]) -> str:
    value = match.group(1)
    spoken = _decimal(re.match(r"(.*)\.(\d+)", value)) if "." in value else None
    return f"{spoken or numbers.cardinal(_to_int(value))} percent"


def _plain_number(match: re.Match[str]) -> str:
    text = match.group(0)
    value = _to_int(text)
    if "," not in text and len(text) == 4 and 1100 <= value <= 2099:
        return numbers.year(value)
    return numbers.cardinal(value)


def _abbreviation(match: re.Match[str]) -> str:
    word = match.group(1)
    expanded = _ABBREVIATIONS.get(word.lower())
    if expanded is None:
        return match.group(0)
    return expanded


def normalize(text: str) -> str:
    """Return text with numbers and abbreviations spelled out, lowercase, ASCII punctuation.

    Output keeps only letters, apostrophes inside words, spaces and the marks , . ? !
    """
    text = text.translate(_PUNCT_MAP)
    text = _RE_CURRENCY.sub(_currency, text)
    text = _RE_PERCENT.sub(_percent, text)
    text = _RE_ORDINAL.sub(lambda m: numbers.ordinal(int(m.group(1))), text)
    text = _RE_NEGATIVE.sub("minus ", text)
    text = _RE_DECIMAL.sub(_decimal, text)
    text = _RE_NUMBER.sub(_plain_number, text)
    text = _RE_ABBREV.sub(_abbreviation, text)
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z' ,.?!-]", " ", text)
    text = re.sub(r"(?<![a-z])'|'(?![a-z])", " ", text)
    text = text.replace("-", " ")
    text = re.sub(r"\s+([,.?!])", r"\1", text)
    text = re.sub(r"([,.?!])(?:\s*[,.?!])+", lambda m: m.group(0)[0], text)
    text = re.sub(r"([,.?!])(?=[a-z])", r"\1 ", text)
    return re.sub(r"\s+", " ", text).strip(" ,")

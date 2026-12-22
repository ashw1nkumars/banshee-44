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

_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)"  # digits with proper thousands separators
_RE_CURRENCY = re.compile(
    rf"([$\u00a3\u20ac])({_NUM})(?:\.(\d{{1,2}}))?(?:\s?(million|billion|thousand))?"
)
_RE_PERCENT = re.compile(rf"({_NUM}(?:\.\d+)?)\s?%")
_RE_ORDINAL = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b", re.IGNORECASE)
_RE_DECIMAL = re.compile(rf"\b({_NUM})\.(\d+)\b")
_RE_NUMBER = re.compile(rf"\b{_NUM}\b")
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


_MAX_DIGITS = 15  # numbers.cardinal stops below 10**15; longer ones are read digit by digit


def _digits(text: str) -> str:
    return text.replace(",", "")


def _spell(text: str) -> str:
    digits = _digits(text)
    if len(digits) > _MAX_DIGITS:
        return numbers.digits(digits)
    return numbers.cardinal(int(digits))


def _count(text: str) -> int:
    """The value for singular or plural decisions; huge numbers count as plural."""
    digits = _digits(text)
    return int(digits) if len(digits) <= _MAX_DIGITS else 10**_MAX_DIGITS


def _plural(unit: str, count: int) -> str:
    if count == 1:
        return unit
    return _CURRENCY_PLURAL.get(unit, unit + "s")


def _currency(match: re.Match[str]) -> str:
    major, minor = _CURRENCY[match.group(1)]
    amount, cents, scale = match.group(2), match.group(3), match.group(4)
    if scale:
        return f"{_spell(amount)} {scale} {_plural(major, 2)}"
    parts = []
    if _count(amount) or not cents:
        parts.append(f"{_spell(amount)} {_plural(major, _count(amount))}")
    if cents:
        value = int(cents.ljust(2, "0"))
        if value:
            parts.append(f"{numbers.cardinal(value)} {_plural(minor, value)}")
    if not parts:
        return f"zero {_plural(major, 0)}"
    return " and ".join(parts)


def _decimal(match: re.Match[str]) -> str:
    return f"{_spell(match.group(1))} point {numbers.digits(match.group(2))}"


def _percent(match: re.Match[str]) -> str:
    whole, _, fraction = match.group(1).partition(".")
    spoken = f"{_spell(whole)} point {numbers.digits(fraction)}" if fraction else _spell(whole)
    return f"{spoken} percent"


def _ordinal(match: re.Match[str]) -> str:
    digits = match.group(1)
    return _spell(digits) if len(digits) > _MAX_DIGITS else numbers.ordinal(int(digits))


def _plain_number(match: re.Match[str]) -> str:
    text = match.group(0)
    if len(text) == 4 and 1100 <= int(text) <= 2099:
        return numbers.year(int(text))
    return _spell(text)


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
    text = _RE_ORDINAL.sub(_ordinal, text)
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

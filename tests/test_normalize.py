import pytest

from banshee44.text import normalize


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Hello, World!", "hello, world!"),
        ("  lots   of   space  ", "lots of space"),
        ("Dr. Smith said hi.", "doctor smith said hi."),
        ("Mr. and Mrs. Jones", "mister and missus jones"),
        ("I have 3 cats", "i have three cats"),
        ("It cost 1,250 units", "it cost one thousand two hundred fifty units"),
        ("the 21st of May", "the twenty first of may"),
        ("born in 1999", "born in nineteen ninety nine"),
        ("in 2024.", "in twenty twenty four."),
        ("pi is 3.14", "pi is three point one four"),
        ("up 50%", "up fifty percent"),
        ("grew 2.5%", "grew two point five percent"),
        ("It is -4 degrees", "it is minus four degrees"),
        ("rock & roll", "rock and roll"),
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("$1", "one dollar"),
        ("$5", "five dollars"),
        ("$1.50", "one dollar and fifty cents"),
        ("$0.99", "ninety nine cents"),
        ("$2.05", "two dollars and five cents"),
        ("\u00a31.01", "one pound and one penny"),
        ("\u20ac3 million", "three million euros"),
    ],
)
def test_currency(raw, expected):
    assert normalize(raw) == expected


def test_punctuation_is_reduced_to_four_marks():
    out = normalize('He said: "wait; (really)" -- ok...')
    assert set(out) <= set("abcdefghijklmnopqrstuvwxyz' ,.?!")
    assert out == "he said, wait, really, ok."


def test_apostrophes_kept_inside_words_only():
    assert normalize("don't 'quote' it's") == "don't quote it's"


def test_unsupported_characters_become_spaces():
    assert normalize("a\u00e9b\ttab") == "a b tab"


def test_empty_and_symbol_only_input():
    assert normalize("") == ""
    assert normalize("  ### ") == ""


def test_zero_currency_and_huge_numbers_do_not_crash():
    assert normalize("$0.00") == "zero dollars"
    assert normalize("$0") == "zero dollars"
    assert normalize("1000000000000000") == "one " + " ".join(["zero"] * 15)
    assert normalize("1000000000000000th").startswith("one zero")


def test_commas_after_numbers_stay_punctuation():
    assert normalize("I have 5, you have 6.") == "i have five, you have six."
    assert normalize("1,2,3") == "one, two, three"
    assert normalize("1,250") == "one thousand two hundred fifty"

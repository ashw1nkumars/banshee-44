import pytest

from banshee44.text import numbers


@pytest.mark.parametrize(
    ("value", "words"),
    [
        (0, "zero"),
        (7, "seven"),
        (13, "thirteen"),
        (20, "twenty"),
        (42, "forty two"),
        (100, "one hundred"),
        (101, "one hundred one"),
        (999, "nine hundred ninety nine"),
        (1000, "one thousand"),
        (1204, "one thousand two hundred four"),
        (12_000, "twelve thousand"),
        (1_000_001, "one million one"),
        (2_500_000_000, "two billion five hundred million"),
        (-5, "minus five"),
    ],
)
def test_cardinal(value, words):
    assert numbers.cardinal(value) == words


def test_cardinal_rejects_huge_numbers():
    with pytest.raises(ValueError):
        numbers.cardinal(10**15)


@pytest.mark.parametrize(
    ("value", "words"),
    [
        (1, "first"),
        (2, "second"),
        (3, "third"),
        (4, "fourth"),
        (5, "fifth"),
        (8, "eighth"),
        (9, "ninth"),
        (12, "twelfth"),
        (20, "twentieth"),
        (21, "twenty first"),
        (100, "one hundredth"),
        (103, "one hundred third"),
    ],
)
def test_ordinal(value, words):
    assert numbers.ordinal(value) == words


@pytest.mark.parametrize(
    ("value", "words"),
    [
        (1999, "nineteen ninety nine"),
        (1900, "nineteen hundred"),
        (1905, "nineteen oh five"),
        (2000, "two thousand"),
        (2009, "two thousand nine"),
        (2024, "twenty twenty four"),
        (1776, "seventeen seventy six"),
    ],
)
def test_year(value, words):
    assert numbers.year(value) == words


def test_digits():
    assert numbers.digits("140") == "one four zero"

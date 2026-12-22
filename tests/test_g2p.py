from pathlib import Path

import pytest

from banshee44.text import G2P, SYMBOLS, decode, encode, load_cmudict

FIXTURE = Path(__file__).parent / "fixtures" / "cmudict_excerpt.dict"


@pytest.fixture(scope="module")
def g2p():
    return G2P(load_cmudict(FIXTURE))


def test_load_skips_comments_and_keeps_first_variant():
    entries = load_cmudict(FIXTURE)
    assert ";;;" not in "".join(entries)
    assert entries["hello"] == ["HH", "AH0", "L", "OW1"]
    assert entries["the"] == ["DH", "AH0"]
    assert "hello(2)" not in entries


def test_trailing_comments_are_not_phonemes():
    assert load_cmudict(FIXTURE)["aalborg"] == ["AO1", "L", "B", "AO0", "R", "G"]


def test_known_word(g2p):
    assert g2p.word("World") == ["W", "ER1", "L", "D"]


def test_plural_from_stem(g2p):
    assert g2p.word("dogs")[-1] == "Z"
    assert g2p.word("dog's")[-1] == "Z"
    assert g2p.word("smiths")[-2:] == ["TH", "S"]


def test_sentence_tokens(g2p):
    tokens = g2p("Hello, world!")
    assert tokens == [
        "HH", "AH0", "L", "OW1", ",", " ", "W", "ER1", "L", "D", "!",
    ]  # fmt: skip


def test_numbers_and_abbreviations_go_through_normalizer(g2p):
    tokens = g2p("Dr. Smith has 2 cats")
    assert tokens[:6] == ["D", "AA1", "K", "T", "ER0", " "]
    assert "T" in tokens and "UW1" in tokens


def test_all_tokens_are_valid_symbols(g2p):
    tokens = g2p("Quick brown foxes jumped over 13 lazy frogs, didn't they?")
    assert all(token in SYMBOLS for token in tokens)
    assert decode(encode(tokens)) == tokens


def test_fallback_handles_unknown_words(g2p):
    phones = g2p.word("blorptastic")
    assert phones
    assert all(p in SYMBOLS for p in phones)
    assert sum(p.endswith("1") for p in phones) == 1


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("ship", ["SH", "IH1", "P"]),
        ("make", ["M", "EY1", "K"]),
        ("night", ["N", "AY1", "T"]),
        ("city", ["S", "IH1", "T", "Y"]),
    ],
)
def test_fallback_rules(g2p, word, expected):
    assert g2p.word(word) == expected


def test_symbol_table_has_no_duplicates_and_pad_is_zero():
    assert len(set(SYMBOLS)) == len(SYMBOLS)
    assert SYMBOLS[0] == "<pad>"
    assert encode(["<pad>"]) == [0]


def test_encode_rejects_unknown_symbol():
    with pytest.raises(KeyError):
        encode(["XX"])

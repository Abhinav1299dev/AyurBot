"""Unit tests for the text helpers shared by NER and lexical retrieval."""

from __future__ import annotations

import pytest

from src.text_utils import clean_user_text, fold, fold_with_map, tokenize

DEVANAGARI_TULSI = "\u0924\u0941\u0932\u0938\u0940"


def test_fold_lowercases_and_strips_latin_accents():
    assert fold("Tulas\u012b V\u0101ta") == "tulasi vata"


def test_fold_map_points_back_to_original_characters():
    text = "Ta\u0304 X"  # "a" followed by a combining macron
    folded, index_map = fold_with_map(text)
    assert folded == "ta x"
    assert len(index_map) == len(folded)
    assert [text[i] for i in index_map] == ["T", "a", " ", "X"]


def test_fold_expands_compatibility_and_case_forms():
    assert fold("\ufb01") == "fi"
    assert fold("STRASSE") == "strasse"


def test_fold_keeps_devanagari_unchanged():
    assert fold(DEVANAGARI_TULSI) == DEVANAGARI_TULSI


@pytest.mark.parametrize("value, expected", [(None, ""), (12, "12"), ("", "")])
def test_clean_user_text_handles_non_strings(value, expected):
    assert clean_user_text(value) == expected


def test_clean_user_text_replaces_control_characters_and_trims():
    assert clean_user_text("  a\x00b\tc\n ") == "a b\tc"


def test_clean_user_text_normalises_to_nfc():
    assert clean_user_text("Ta\u0304") == "T\u0101"


def test_tokenize_drops_stopwords_and_numbers_and_stems_plurals():
    tokens = tokenize("Tell me about the wounds of Tulas\u012b in 2024 and cough")
    assert tokens == ["wound", "tulasi", "cough"]


def test_tokenize_can_keep_stopwords():
    assert tokenize("glass is the best", remove_stopwords=False) == ["glass", "is", "the", "best"]


def test_tokenize_strips_stray_underscores():
    assert tokenize("snake_case __ _x_") == ["snake_case", "x"]

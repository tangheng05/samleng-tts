import pytest

from samleng.eval import english_sounds as english
from samleng.eval.english_sounds import (
    distance,
    luck,
    phone_classes,
    text_classes,
    word_phones,
)


@pytest.fixture(autouse=True)
def small_dictionary(monkeypatch):
    words = {
        "meeting": "M IY1 T IH0 NG",
        "a": "EY1",
        "i": "AY1",
        "check": "CH EH1 K",
        "in": "IH0 N",
        "the": "DH AH0",
        "budget": "B AH1 JH IH0 T",
        "window": "W IH1 N D OW0",
        "seven": "S EH1 V AH0 N",
        "famous": "F EY1 M AH0 S",
        "yellow": "Y EH1 L OW0",
    }
    table = {w: p.split() for w, p in words.items()}
    monkeypatch.setattr(english, "_dict", lambda: table)
    english._decoys.cache_clear()
    yield
    english._decoys.cache_clear()


def test_word_phones_handles_letters_and_hyphens():
    assert word_phones("AI") == word_phones("a") + word_phones("i")
    assert word_phones("check-in") == word_phones("check") + word_phones("in")
    assert word_phones("zzz") is None


def test_finds_a_word_inside_other_speech():
    heard = text_classes("the meeting the")
    assert distance(word_phones("meeting"), heard) == 0
    assert distance(word_phones("budget"), heard) > 0.3


def test_text_and_ipa_give_the_same_classes():
    assert phone_classes("m iː ɾ ɪ ŋ") == word_phones("meeting")


def test_luck_separates_said_from_absent_words():
    heard = phone_classes("k ɲ o m m iː t ɪ ŋ m aː ŋ")
    assert luck("meeting", heard) == 0
    assert luck("budget", heard) > 0


def test_silence_is_never_a_match():
    assert luck("meeting", "") == 1


def test_heard_needs_only_one_listener():
    assert english.heard("meeting", "", word_phones("meeting"))
    assert not english.heard("meeting", "", "")

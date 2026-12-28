import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from word_survey import cover, hits


def test_cover_stops_when_every_word_has_enough_sentences():
    sentences = {"aa": {"x", "y"}, "bb": {"x"}, "cc": {"y"}, "dd": {"x", "y"}}
    assert sorted(cover(sentences, 2, 10)) == ["aa", "dd"]
    assert len(cover(sentences, 2, 1)) == 1


def test_hits_per_khmer_word():
    items = [{"id": "km-0", "text": "មេឃល្អ។"}]
    heard = {"km-0": {"asr": "នេះល្អ", "said": None, "sounds": None}}
    assert hits(items, heard) == {("km-0", "មេឃ"): False, ("km-0", "ល្អ"): True}


def test_hits_skip_english_words_without_a_pronunciation():
    items = [{"id": "en-0", "text": "មើល vlog និង file ។"}]
    heard = {"en-0": {"asr": "", "said": "", "sounds": ""}}
    assert [w for _, w in hits(items, heard)] == ["file"]


def test_hits_on_one_word_only():
    items = [
        {"id": "km-0", "text": "មេឃល្អ។", "word": "ល្អ"},
        {"id": "en-0", "text": "File នៅ phone ។", "word": "file"},
    ]
    heard = {i: {"asr": "ល្អ", "said": "", "sounds": ""} for i in ("km-0", "en-0")}
    assert [w for _, w in hits(items, heard)] == ["ល្អ", "File"]

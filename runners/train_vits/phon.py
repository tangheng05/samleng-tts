"""Khmer text → one character per phoneme, so the student reads sounds instead of spelling.

Phonemes come from khmerphonemizer (lexicon + FST). Each phoneme is written as one symbol
that already exists in the base model's character set, so the base checkpoint loads unchanged;
consonants reuse the Khmer letter for the same sound to keep some of the base's prior.
"""

import re

from khmercut import tokenize
from khmerphonemizer import _lexicon_dict, phonemize_single

CODE = {
    # Khmer consonants
    "k": "ក", "kʰ": "ខ", "ŋ": "ង", "c": "ច", "cʰ": "ឆ", "ɲ": "ញ", "ɗ": "ដ",
    "t": "ត", "tʰ": "ថ", "n": "ន", "ɓ": "ប", "p": "ព", "pʰ": "ផ", "m": "ម",
    "j": "យ", "r": "រ", "l": "ល", "ʋ": "វ", "w": "ឝ", "s": "ស", "h": "ហ", "ʔ": "អ",
    # vowels
    "i": "ិ", "iː": "ី", "ɨ": "ឹ", "ɨː": "ឺ", "u": "ុ", "uː": "ូ", "ə": "ើ", "əː": "ឿ",
    "e": "េ", "eː": "ៀ", "ɛ": "ែ", "ɛː": "ៃ", "a": "ៈ", "aː": "ា", "ɑ": "់", "ɑː": "ៅ",
    "o": "ោ", "oː": "ួ", "ɔ": "៌", "ɔː": "៊", "ĕ": "៍", "ŏ": "៎", "ŭ": "៏", "ɪ": "ឥ",
    "ɪː": "ឦ", "ɪ̯": "ឨ", "ʊ": "ឧ", "ʊ̯": "ឩ", "æ": "ឪ", "æː": "ឫ", "ɒ": "ឬ", "ʌ": "ឭ",
    "ɜ": "ឯ", "ɜː": "ឮ", "ɝ": "ឰ", "ɝː": "ឱ", "ɚ": "ឲ", "l̩": "ឳ", "n̩": "ឣ", "m̩": "ឤ",
    # sounds only English words use
    "f": "f", "ɡ": "g", "d": "d", "z": "z", "b": "b", "v": "v", "ʃ": "x", "t͡ʃ": "q",
    "d͡ʒ": "j", "θ": "y", "ð": "c", "ʒ": "e", "ɹ": "r", "ɫ": "l", "ʍ": "w",
}  # fmt: skip
WORD = re.compile(r"[A-Za-z\u1780-\u17d3\u17dd]+")
KEEP = set("។?!,")
COENG_TA, COENG_DA = "្ត", "្ដ"


def word_phonemes(word: str) -> list[str]:
    folded = word.replace(COENG_TA, COENG_DA)
    if word.lower() not in _lexicon_dict and folded in _lexicon_dict:
        word = folded
    return phonemize_single(word) or []


def to_codes(text: str) -> str:
    """Phoneme symbols per word, words separated by spaces; ៗ repeats the word before it."""
    out: list[str] = []
    last = ""
    for token in tokenize(text):
        for piece in re.findall(
            r"[A-Za-z\u1780-\u17d3\u17dd]+|ៗ|[^A-Za-z\u1780-\u17d3\u17dd]", token
        ):
            if piece == "ៗ":
                out.append(last)
            elif WORD.fullmatch(piece):
                last = "".join(CODE.get(p, "") for p in word_phonemes(piece))
                out.append(last)
            elif piece in KEEP:
                out.append(piece)
    return re.sub(r" +", " ", " ".join(x for x in out if x)).strip()

"""Is an English word audible in a clip? Compares sounds, not spelling.

A recognizer's output (phones, or text turned into phones) is searched for the word's
pronunciation. The raw match is then ranked against random English words of the same length:
a short word matches almost anything by luck, so only beating the decoys counts as heard.
"""

import random
import re
from functools import cache

from samleng.en2km import load_cmudict

# Sounds a Khmer accent merges, or that recognizers write in several ways, share a class.
_CLASSES = {
    "P": "p b ɓ pʰ P B",
    "T": "t d ɗ ɾ tʰ ʔ θ ð T D TH DH",
    "K": "k ɡ g kʰ K G",
    "C": "tʃ dʒ tɕ c ɟ tɕʰ ʃ ʒ ɕ CH JH SH ZH",
    "S": "s z S Z",
    "F": "f v F V",
    "H": "h x HH",
    "M": "m M",
    "N": "n ɲ n̩ N",
    "G": "ŋ NG",
    "L": "l ɹ r ɫ ɻ ʀ ʁ əl L R",
    "W": "w ʋ W",
    "Y": "j Y",
    "i": "i iː ɪ ᵻ IY IH",
    "e": "e eː ɛ ɛː eɪ æ EY EH AE",
    "a": "a aː ɑ ɑː ʌ ɐ ə ɜ ɜː ɚ aɪ aʊ AA AH ER AY AW",
    "o": "o oː ɔ ɔː oʊ əʊ ɒ ɔɪ AO OW OY",
    "u": "u uː ʊ ʉ ɯ y UW UH",
}
CLASS = {s: c for c, symbols in _CLASSES.items() for s in symbols.split()}
_VOWELS = set("ieaou")
_EXTRA = {"tiktok": ["T", "IH", "K", "T", "AA", "K"]}


@cache
def _dict() -> dict[str, list[str]]:
    return load_cmudict()


def word_phones(word: str) -> str | None:
    """Sound classes of an English word; capitals-only words are spelled letter by letter."""
    cmu = _dict()
    if word.isupper() and 1 < len(word) <= 5:
        parts = list(word.lower())
    else:
        parts = [p for p in re.split(r"[-']", word.lower()) if p]
        if word.lower() in cmu:
            parts = [word.lower()]
    phones = [_EXTRA.get(p) or cmu.get(p) for p in parts]
    if not phones or None in phones:
        return None
    return "".join(CLASS[p.rstrip("012")] for ps in phones for p in ps)


def text_classes(text: str) -> str:
    """Sound classes of recognized English text; unknown words are left out."""
    return "".join(
        word_phones(w) or "" for w in re.findall(r"[A-Za-z][A-Za-z'-]*", text)
    )


def phone_classes(phones: str) -> str:
    """Sound classes of space-separated IPA symbols (length and unknown marks dropped)."""
    out = (
        CLASS.get(p) or CLASS.get(p.rstrip("ː")) or CLASS.get(p[:1])
        for p in phones.split()
    )
    return "".join(c for c in out if c)


def distance(word: str, heard: str) -> float:
    """Edits per sound to find `word` anywhere inside `heard` (0 = there exactly, 1 = absent)."""
    prev = [0.0] * (len(heard) + 1)
    for i, a in enumerate(word, 1):
        row = [float(i)]
        for j, b in enumerate(heard, 1):
            swap = 0.0 if a == b else 0.5 if a in _VOWELS and b in _VOWELS else 1.0
            row.append(min(prev[j - 1] + swap, prev[j] + 1, row[-1] + 1))
        prev = row
    return min(prev) / len(word)


@cache
def _decoys(n: int, count: int = 300) -> tuple[str, ...]:
    pool = sorted(
        {c for w in _dict() if w.isalpha() and (c := word_phones(w)) and len(c) == n}
    )
    return tuple(random.Random(n).sample(pool, min(count, len(pool))))


def luck(word: str, heard: str) -> float:
    """Share of random same-length words that match `heard` at least as well (0 = clearly heard)."""
    target = word_phones(word)
    if target is None:
        raise KeyError(f"no pronunciation for {word!r}")
    d = distance(target, heard)
    decoys = [w for w in _decoys(len(target)) if w != target]
    return sum(distance(w, heard) <= d for w in decoys) / len(decoys)


# Set on 40 clips a native listener marked clear / not clear (2026-12-22).
HEARD_BELOW = 0.1


def heard(word: str, *listeners: str) -> bool:
    """True if any recognizer's sound classes contain the word clearly better than chance."""
    return any(luck(word, x) < HEARD_BELOW for x in listeners)

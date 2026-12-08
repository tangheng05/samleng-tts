"""Per-phrase delivery for tutor replies: praise fast and bright, questions slower and clear.

Khmer has no lexical tone, so phrase-level pitch moves do not change word meaning.
The plan is applied at playback: speed per phrase, pitch range and offset by PSOLA.
"""

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

PHRASE = re.compile(r"[^!?។៕…\n]+[!?។៕…]*")
TRAILING = " \t!?។៕…,.​"

PRAISE_START = (
    "ចាស",
    "បាទ",
    "ល្អ",
    "ពូកែ",
    "ត្រូវហើយ",
    "សួស្ដី",
    "សួស្តី",
    "អស្ចារ្យ",
    "ឆ្លាត",
    "អបអរ",
    "ហ្នឹងហើយ",
    "អរគុណ",
    "វ៉ាវ",
)
# Praise glued to a question ("ពូកែណាស់តើ…?"): split before តើ, but not inside a cluster (ផ្តើម).
GLUED_QUESTION = re.compile("(?<!\u17d2)(?=តើ)")
YES_NO_END = ("ទេ", "អត់", "ឬនៅ", "ហើយឬនៅ", "មែនទេ", "ទេឬ")


@dataclass(frozen=True)
class Delivery:
    kind: str
    length_scale: float
    pitch_range: float
    pitch_shift: float  # semitones, whole phrase
    pause_after: float = 0.2  # seconds of silence before the next phrase


STYLES = {
    "praise": Delivery("praise", 1.0, 1.5, 1.0, 0.4),
    "encourage": Delivery("encourage", 1.05, 1.4, 0.5, 0.35),
    "yes_no": Delivery("yes_no", 1.15, 1.3, 0.0),
    "wh": Delivery("wh", 1.2, 1.2, 0.0),
    "statement": Delivery("statement", 1.15, 1.15, 0.0),
}


# Sums read aloud ("ពីរបូកមួយស្មើបី") need room for every number word.
MATH = ("បូក", "ដក", "គុណ", "ចែក", "ស្មើ", "ត្រា")
MATH_LENGTH = 1.25


def load_styles(path: str | Path | None) -> dict[str, Delivery]:
    """STYLES with overrides from a JSON file: {"wh": {"length_scale": 1.1}, ...}."""
    if not path:
        return STYLES
    over = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: replace(d, **over.get(k, {})) for k, d in STYLES.items()}


def phrases(text: str) -> list[str]:
    out = []
    for p in (p.strip() for p in PHRASE.findall(text) if p.strip(TRAILING)):
        head, *rest = GLUED_QUESTION.split(p, maxsplit=1)
        head = head.strip()
        if rest and head.replace(" ", "").startswith(PRAISE_START):
            out += [head.rstrip(",") + " !", rest[0].strip()]
        else:
            out.append(p)
    return out


def kind(phrase: str) -> str:
    core = phrase.strip(TRAILING).replace(" ", "")
    end = phrase.rstrip()[-1:] if phrase.rstrip() else ""
    if end == "?":
        return "yes_no" if core.endswith(YES_NO_END) else "wh"
    if end == "!":
        short = len(core) <= 20
        return "praise" if short or core.startswith(PRAISE_START) else "encourage"
    return "statement"


def join_praise(pieces: list[tuple[str, Delivery]]) -> list[tuple[str, Delivery]]:
    """Read praise phrases in a row (ត្រូវហើយ ! ពូកែណាស់ !) as one, so the melody flows."""
    out: list[tuple[str, Delivery]] = []
    for text, d in pieces:
        if out and d.kind == "praise" and out[-1][1].kind == "praise":
            out[-1] = (f"{out[-1][0]} {text}", d)
        else:
            out.append((text, d))
    return out


def plan(text: str, styles: dict[str, Delivery] = STYLES) -> list[tuple[str, Delivery]]:
    out = []
    for p in phrases(text):
        d = styles[kind(p)]
        if any(w in p for w in MATH) and d.length_scale < MATH_LENGTH:
            d = replace(d, length_scale=MATH_LENGTH)
        out.append((p, d))
    return join_praise(out)

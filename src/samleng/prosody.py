"""Per-phrase delivery for tutor replies: praise fast and bright, questions slower and clear.

Khmer has no lexical tone, so phrase-level pitch moves do not change word meaning.
The plan is applied at playback: speed per phrase, pitch range and offset by PSOLA.
"""

import re
from dataclasses import dataclass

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
YES_NO_END = ("ទេ", "អត់", "ឬនៅ", "ហើយឬនៅ", "មែនទេ", "ទេឬ")


@dataclass(frozen=True)
class Delivery:
    kind: str
    length_scale: float
    pitch_range: float
    pitch_shift: float  # semitones, whole phrase


STYLES = {
    "praise": Delivery("praise", 1.0, 1.5, 2.0),
    "encourage": Delivery("encourage", 1.05, 1.4, 1.0),
    "yes_no": Delivery("yes_no", 1.15, 1.3, 0.0),
    "wh": Delivery("wh", 1.2, 1.2, 0.0),
    "statement": Delivery("statement", 1.15, 1.15, 0.0),
}


def phrases(text: str) -> list[str]:
    return [p.strip() for p in PHRASE.findall(text) if p.strip(TRAILING)]


def kind(phrase: str) -> str:
    core = phrase.strip(TRAILING).replace(" ", "")
    end = phrase.rstrip()[-1:] if phrase.rstrip() else ""
    if end == "?":
        return "yes_no" if core.endswith(YES_NO_END) else "wh"
    if end == "!":
        short = len(core) <= 20
        return "praise" if short or core.startswith(PRAISE_START) else "encourage"
    return "statement"


def plan(text: str, styles: dict[str, Delivery] = STYLES) -> list[tuple[str, Delivery]]:
    return [(p, styles[kind(p)]) for p in phrases(text)]

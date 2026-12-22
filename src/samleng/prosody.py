"""Per-phrase delivery for tutor replies: praise fast and bright, questions slower and clear.

Khmer has no lexical tone, so phrase-level pitch moves do not change word meaning.
The plan is applied at playback: speed per phrase, pitch range and offset by PSOLA.
"""

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

PHRASE = re.compile(r"[^!?។៕…\n]+[!?។៕…]*")
# A cut inside a sentence (a line break, no end mark) is a breath, not a stop.
SOFT_PAUSE = 0.1
# Where a Khmer teacher takes a breath inside a sentence, learned from Gemini 3.1 Pro on 880
# tutor lines (owner preferred these breaths 11 to 2): before a question-opening តើ, before
# ដូច្នេះ, before ហើយ meaning "and then", between ទេ and តែ/យើង, after the particle មើល៍ or a colon.
BREATH = re.compile(
    "(?<!\u17d2) ?(?=តើ|ដូច្នេះ)"
    "|(?<!ត្រូវ)(?<!បន្តិច)(?<!ជិត)(?<!យល់)(?<!ចប់)(?<!រួច)(?<!ដល់)(?<!មើល)(?<!\u17d2)"
    " ?(?=ហើយ ?(?!កូន|ប្អូន|ពូកែ|ឬ|នៅ|ណា|តើ|ទេ|ហ្នឹង|ហើយ))"
    "|(?<=ទេ) ?(?=តែ|យើង)"
    "|(?:(?<=មើល៍)|(?<=មើល៎)|(?<=:)) ?"
)
MIN_BREATH = 6  # letters on each side, so a breath never strands a word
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
# Praise glued to a question ("ពូកែណាស់តើ…?"): split before a question-opening តើ, never
# inside a cluster (ផ្តើម) and never before a final "of course" តើ (បានតើ !, ហើយតើកូន !).
GLUED_QUESTION = re.compile("(?<!\u17d2)(?=តើ)")
YES_NO_END = ("ទេ", "អត់", "នៅ", "មែនទេ", "ទេឬ")
# Final particles of a gentle request: មើល (try), ទៅ (go ahead), សិន (first), មក (come).
# ណា / ណា៎ at the end soften a reminder (កុំភ្លេចត្រាមួយណា ។); ណា ? stays a "where" question.
REQUEST_END = ("មើល", "មើល៍", "មើល៎", "ទៅ", "សិន", "មក", "ផង", "ណា៎", "សិនណា")
REQUEST_START = ("តោះ", "សាក", "ចូរ", "កុំ")
# Gentle correction or comfort (ខុសបន្តិចហើយកូន ។, ជិតត្រូវហើយ !, មិនអីទេ !).
COMFORT = re.compile("^(?:មិន|គ្មាន|អូ ?ជិត|ជិត)|ខុស|មិនទាន់ត្រូវ")
# A warning is not praise, however short (ប្រយ័ត្ន !).
WARNING = "ប្រយ័ត្ន"
# "try to ..." anywhere in the phrase (ប្អូនសាកអាន…), as whole verbs: សាក alone also starts សាកល.
TRY = re.compile("សាក(?:គិត|អាន|មើល|បូក|ដក|គុណ|ចែក|ធ្វើ|រាប់|និយាយ|សរសេរ|ស្ដាប់)")
# Words of praise inside a longer exclamation (កូនឆ្លើយបានត្រឹមត្រូវហើយ !).
PRAISE_WORD = ("ត្រឹមត្រូវ", "ពូកែ", "ល្អណាស់", "អស្ចារ្យ", "ឆ្លាត")
# Open-question words; ណា only when it is not ណាស់ (very).
WH = re.compile("ប៉ុន្មាន|អ្វី|អី|ម៉េច|ហេតុអី|នរណា|ប៉ុណ្ណា|ណា(?!ស់)")


@dataclass(frozen=True)
class Delivery:
    kind: str
    length_scale: float
    pitch_range: float
    pitch_shift: float  # semitones, whole phrase
    pause_after: float = 0.2  # seconds of silence before the next phrase
    end_lift: float = 0.0  # semitones added at the phrase end (ramp, last 40%)


STYLES = {
    "praise": Delivery("praise", 1.0, 1.5, 1.0, 0.4),
    "encourage": Delivery("encourage", 1.05, 1.4, 0.5, 0.35),
    "yes_no": Delivery("yes_no", 1.15, 1.3, 0.0),
    "wh": Delivery("wh", 1.2, 1.2, 0.0),
    "comfort": Delivery("comfort", 1.1, 1.2, 0.0, 0.3),
    "statement": Delivery("statement", 1.15, 1.15, 0.0),
}


# Style labels: signs that never occur in our text, put around every sentence of one style
# in training (and at speaking time), so one model holds a calm and a lively melody.
STYLE_TAGS = {"lively": "\u17d9"}


def style_tag(text: str, style: str | None) -> str:
    if not style:
        return text
    tag = STYLE_TAGS[style]
    return f"{tag}{text}{tag}"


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
        question = bool(rest) and p.rstrip().endswith("?")
        if question and len(rest[0].strip(TRAILING).replace(" ", "")) < 8:
            question = False
        if question and head.replace(" ", "").startswith(PRAISE_START):
            out += [head.rstrip(",") + " !", rest[0].strip()]
        else:
            out.append(p)
    return out


def breaths(phrase: str) -> list[str]:
    """Split one phrase at its inner breaths; a piece without an end mark gets a short pause."""
    letters = lambda t: len(t.strip(TRAILING).replace(" ", ""))  # noqa: E731
    out, start = [], 0
    for m in BREATH.finditer(phrase):
        cut = m.start()
        if (
            letters(phrase[start:cut]) >= MIN_BREATH
            and letters(phrase[m.end() :]) >= MIN_BREATH
        ):
            out.append(phrase[start:cut].strip())
            start = m.end()
    return [*out, phrase[start:].strip()]


def kind(phrase: str) -> str:
    core = phrase.strip(TRAILING).replace(" ", "")
    end = phrase.rstrip()[-1:] if phrase.rstrip() else ""
    if end != "?" and COMFORT.search(core):
        return "comfort"
    trying = TRY.search(core) and not WH.search(core)
    reminder = end != "?" and core.endswith("ណា")
    if (
        core.endswith(REQUEST_END)
        or core.startswith(REQUEST_START)
        or trying
        or reminder
    ):
        return "encourage"
    if end == "?":
        if core.endswith(YES_NO_END):
            return "yes_no"
        # ចុះ … វិញ ? ("and what about …?") asks for an answer, like ប៉ុន្មាន.
        return "wh" if WH.search(core) or core.startswith("ចុះ") else "yes_no"
    if core.startswith(WARNING):
        return "statement"
    praise = core.startswith(PRAISE_START) or any(w in core for w in PRAISE_WORD)
    if end == "!":
        return "praise" if praise or len(core) <= 20 else "encourage"
    return "praise" if any(w in core for w in PRAISE_WORD) else "statement"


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
    for p in (b for whole in phrases(text) for b in breaths(whole)):
        d = styles[kind(p)]
        if any(w in p for w in MATH) and d.length_scale < MATH_LENGTH:
            d = replace(d, length_scale=MATH_LENGTH)
        if p.rstrip()[-1:] not in "!?។៕…":
            d = replace(d, pause_after=SOFT_PAUSE)
        out.append((p, d))
    return join_praise(out)

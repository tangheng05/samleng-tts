"""Find everyday words our voice says badly although its teacher says them well.

uv run python scripts/word_survey.py pick real.jsonl manifest.jsonl    # -> outputs/survey/tts_in.jsonl
uv run python scripts/word_survey.py report teacher live v37 [--out FILE.md]

pick: held-out real speech sentences (NXKMER text, CC-BY-4.0) that cover common Khmer words, plus
trained mixed sentences that cover English words. report: reads outputs/survey/<system>/*.wav.
A Khmer word is weak where the recognizer hears it in the teacher's clip and not in ours.
--dir points report at another folder; rows with a "word" are scored on that word only.
"""

import argparse
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

from samleng.bench import load_bench
from samleng.data import LeakCheck, english_words
from samleng.eval.cer import normalize_khmer
from samleng.eval.english_sounds import (
    HEARD_BELOW,
    luck,
    phone_classes,
    text_classes,
    word_phones,
)
from samleng.eval.errors import word_read
from samleng.paths import OUTPUT_DIR, ROOT
from samleng.runners import read_jsonl, run, write_jsonl

SURVEY = OUTPUT_DIR / "survey"
KM_WORD = re.compile(r"^[ក-៿]{2,}$")
BAD = re.compile(r"[A-Za-z0-9០-៩\[\]{}()<>|=_*#@/\\~^`\"“”«»:;]")


def km_words(text: str) -> set[str]:
    import khmercut

    return {t for t in khmercut.tokenize(text) if KM_WORD.match(t)}


def cover(sentences: dict[str, set[str]], per_word: int, n: int) -> list[str]:
    """Greedy pick: each next sentence adds the most words still short of per_word sentences."""
    need = Counter({w: per_word for ws in sentences.values() for w in ws})
    left, chosen = dict(sentences), []
    while left and len(chosen) < n:
        gains = {s: sum(need[w] > 0 for w in ws) / len(s) for s, ws in left.items()}
        best = max(gains, key=gains.get)
        if not gains[best]:
            break
        need.subtract(left.pop(best))
        chosen.append(best)
    return chosen


def pick(args) -> None:
    # ៙ is the lively style label, not text.
    trained = {
        r["text"].replace("៙", "").replace(" ។", "។")
        for r in read_jsonl(args.manifest)
        if not r["id"].endswith("-km")
    }
    seen = {normalize_khmer(t) for t in trained}
    leak = LeakCheck(
        [it.text for it in load_bench(ROOT / "bench" / "khmertts_bench_v1.jsonl")]
    )
    rows = []
    for r in read_jsonl(args.real):
        if r["kind"] == "real" and r["speaker"].startswith("nxkmer:"):
            t = unicodedata.normalize(
                "NFC", re.sub("[\u200b-\u200d\ufeff]", "", r["text"])
            )
            t = re.sub(r"\s+", " ", t).strip()
            if 25 <= len(t) <= 80 and t.endswith(("។", "?", "!")) and not BAD.search(t):
                rows.append(t)
    rows = sorted(set(rows))
    random.Random(0).shuffle(rows)
    pool = {t: km_words(t) for t in rows[: args.pool]}
    common = Counter(w for ws in pool.values() for w in ws)
    # Every word common enough to be a real spelling: transcripts of free speech have typos.
    khmer = {
        t: {w for w in ws if common[w] >= 15}
        for t, ws in pool.items()
        if all(common[w] >= 4 for w in ws)
        and normalize_khmer(t) not in seen
        and not leak(t)
    }
    mixed = {
        t: {w.lower() for w in english_words(t)}
        for t in sorted(trained)
        if english_words(t) and len(t) <= 80
    }
    out = [
        {"id": f"km-{i:03}", "text": t}
        for i, t in enumerate(cover(khmer, 3, args.khmer))
    ] + [
        {"id": f"en-{i:03}", "text": t}
        for i, t in enumerate(cover(mixed, 1, args.english))
    ]
    write_jsonl(SURVEY / "tts_in.jsonl", out)
    counts = Counter(w for r in out if r["id"][0] == "k" for w in khmer[r["text"]])
    english = {w for r in out if r["id"][0] == "e" for w in mixed[r["text"]]}
    print(
        f"{len(out)} sentences; Khmer words in 3+ sentences: "
        f"{sum(c >= 3 for c in counts.values())}; English words: {len(english)}"
    )


def listen(system: str, items: list[dict], root: Path = SURVEY) -> dict[str, dict]:
    """Khmer transcript, and for mixed sentences what the two English listeners heard. Cached."""
    d = root / system
    clips = [
        {"id": r["id"], "audio": str((d / f"{r['id']}.wav").resolve())} for r in items
    ]
    english = [c for c in clips if c["id"].startswith("en-")]
    todo, asr = d / "asr_in.jsonl", d / "asr_out.jsonl"
    en_todo, phones, words = (
        d / f"english_{n}.jsonl" for n in ("in", "phones", "words")
    )
    if not asr.exists():
        write_jsonl(todo, clips)
        run("asr_qwen", "transcribe.py", todo, asr)
    if not phones.exists():
        write_jsonl(en_todo, english)
        run("asr_english", "hear.py", en_todo, phones)
    if not words.exists():
        from samleng.eval.english import transcribe_english

        texts = transcribe_english([c["audio"] for c in english], max_new_tokens=60)
        write_jsonl(
            words,
            [{"id": c["id"], "text": t} for c, t in zip(english, texts, strict=True)],
        )
    said = {r["id"]: text_classes(r["text"]) for r in read_jsonl(words)}
    sounds = {r["id"]: phone_classes(r["text"]) for r in read_jsonl(phones)}
    return {
        r["id"]: {
            "asr": r["text"],
            "said": said.get(r["id"]),
            "sounds": sounds.get(r["id"]),
        }
        for r in read_jsonl(asr)
    }


def hits(items: list[dict], heard: dict[str, dict]) -> dict[tuple[str, str], bool]:
    """(sentence id, word) -> heard right."""
    out = {}
    for r in items:
        h, only = heard[r["id"]], r.get("word")
        if r["id"].startswith("km-"):
            for w in {only} if only else km_words(r["text"]):
                if (ok := word_read(r["text"], h["asr"], w)) is not None:
                    out[r["id"], w] = ok
        else:
            for w in english_words(r["text"], keep_case=True):
                if only and w.lower() != only.lower():
                    continue
                if not word_phones(w):  # not in CMUdict (vlog, emoji)
                    continue
                out[r["id"], w] = (
                    min(luck(w, h["said"]), luck(w, h["sounds"])) < HEARD_BELOW
                )
    return out


def report(args) -> None:
    items = read_jsonl(args.dir / "tts_in.jsonl")
    df = pd.DataFrame(
        {s: hits(items, listen(s, items, args.dir)) for s in args.systems}
    )
    teacher, *ours = args.systems
    df.index.names = ["id", "word"]
    df = df.reset_index()
    df["kind"] = df.id.str[:2]
    share = 100 * df.groupby("kind")[args.systems].mean()
    good = df[df[teacher]]
    words = good.groupby(["kind", "word"])[ours].agg(["sum", "count"])
    table = pd.DataFrame(
        {"sentences": words[ours[0]]["count"]}
        | {f"{s} missed": words[s]["count"] - words[s]["sum"] for s in ours}
    ).reset_index()
    last = f"{ours[-1]} missed"
    weak = table[table[last] > 0].assign(rate=lambda t: t[last] / t.sentences)
    weak = weak.sort_values(["kind", last, "rate"], ascending=[True, False, False])
    text = (
        "# Word survey\n\nWords heard (%), all sentences:\n\n"
        + share.round(1).to_markdown()
        + "\n\nMissed = sentences where the teacher's clip has the word and ours does not.\n\n"
        + weak.round(2).to_markdown(index=False)
        + "\n"
    )
    df.to_csv(args.dir / "words.csv", index=False)
    (args.out or args.dir / "report.md").write_text(text, encoding="utf-8")
    print(text[:3000])


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("pick")
    p.add_argument("real", type=Path, help="VoxPocket-TTS-Khmer-Data train.jsonl")
    p.add_argument("manifest", type=Path, help="training manifest of the newest model")
    p.add_argument("--khmer", type=int, default=500)
    p.add_argument("--english", type=int, default=250)
    p.add_argument("--pool", type=int, default=12000, help="real sentences to look at")
    p.set_defaults(func=pick)
    p = sub.add_parser("report")
    p.add_argument("systems", nargs="+", help="teacher first, newest model last")
    p.add_argument("--dir", type=Path, default=SURVEY)
    p.add_argument("--out", type=Path, help="default: report.md in --dir")
    p.set_defaults(func=report)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

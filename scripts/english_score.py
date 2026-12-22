"""How many English words of the bench's mixed sentences are audible, per system.

uv run python scripts/english_score.py gemini=<wav dir> ours=<wav dir>,<seed 1 dir>,<seed 2 dir> [--out FILE.md]

Whisper (forced to English) and a phone recognizer listen; a word counts when either hears it
clearly better than random words (samleng.eval.english_sounds). Agreed with the owner's ear on
36 of 40 clips (2026-12-22); its misses were clear words of our own voice, so it is strict on us.
It also "hears" about 1 word in 10 that is not there, equally for every system: compare, never quote alone.
The first system is the reference of the paired test. Transcripts are cached beside each wav dir.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

from samleng.bench import load_bench
from samleng.data import english_words
from samleng.eval.english_sounds import heard, phone_classes, text_classes
from samleng.paths import ROOT
from samleng.runners import read_jsonl, run, write_jsonl

BENCH = ROOT / "bench" / "khmertts_bench_v1.jsonl"
SPLIT = ROOT / "bench" / "khmertts_bench_v1_mixed_split.json"


def listen(wavs: Path) -> dict[str, tuple[str, str]]:
    """Sound classes both recognizers heard, per mixed clip."""
    clips = [
        {"id": p.stem, "audio": str(p.resolve())}
        for p in sorted(wavs.glob("mixed-*.wav"))
    ]
    if not clips:
        raise SystemExit(f"no mixed-*.wav in {wavs}")
    phones, words = (
        wavs.parent / f"{wavs.name}_english_{n}.jsonl" for n in ("phones", "words")
    )
    if not phones.exists():
        todo = wavs.parent / f"{wavs.name}_english_in.jsonl"
        write_jsonl(todo, clips)
        run("asr_english", "hear.py", todo, phones)
    if not words.exists():
        from samleng.eval.english import transcribe_english

        texts = transcribe_english([c["audio"] for c in clips], max_new_tokens=60)
        write_jsonl(
            words,
            [{"id": c["id"], "text": t} for c, t in zip(clips, texts, strict=True)],
        )
    said = {r["id"]: text_classes(r["text"]) for r in read_jsonl(words)}
    return {
        r["id"]: (said[r["id"]], phone_classes(r["text"])) for r in read_jsonl(phones)
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="+", metavar="LABEL=DIR[,DIR...]")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    banned = set(json.loads(SPLIT.read_text())["banned"])
    mixed = {it.id: it.text for it in load_bench(BENCH) if it.category == "mixed"}
    table = {}
    for spec in args.systems:
        label, dirs = spec.split("=", 1)
        takes = [listen(Path(d)) for d in dirs.split(",")]
        table[label] = {
            (i, w): sum(heard(w, *t[i]) for t in takes) / len(takes)
            for i, text in mixed.items()
            for w in english_words(text, keep_case=True)
        }
    df = pd.DataFrame(table)
    unseen = df.index.get_level_values(1).str.lower().isin(banned)
    groups = {"all words": df, "never trained": df[unseen], "trained": df[~unseen]}
    rows = {f"{g} ({len(d)})": (100 * d.mean()).round(1) for g, d in groups.items()}
    text = "# English words heard (%)\n\n" + pd.DataFrame(rows).to_markdown() + "\n"
    ref = df.columns[0]
    for other in df.columns[1:]:
        diff = df[other] - df[ref]
        p = wilcoxon(diff).pvalue if diff.any() else 1.0
        text += f"\n{other} vs {ref}: {(diff > 0).sum()} words better, {(diff < 0).sum()} worse, p {p:.2g}\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

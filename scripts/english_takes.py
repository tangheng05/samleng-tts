"""Which English words are audible in each teacher take of a batch.

uv run python scripts/english_takes.py v16g v16h   # -> outputs/distill/<batch>/english.jsonl

Same listeners as english_score.py. One row per kept clip with English:
{"id", "luck": {word: share of random words that match as well}}; under HEARD_BELOW = heard.
Transcripts are cached in the batch folder.
"""

import argparse

from samleng.data import english_words
from samleng.eval.english_sounds import (
    HEARD_BELOW,
    luck,
    phone_classes,
    text_classes,
    word_phones,
)
from samleng.paths import OUTPUT_DIR
from samleng.runners import read_jsonl, run, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batches", nargs="+")
    args = ap.parse_args()
    for batch in args.batches:
        d = OUTPUT_DIR / "distill" / batch
        clips = {
            r["id"]: r
            for r in read_jsonl(d / "manifest.jsonl")
            if "reject" not in r and english_words(r["text"])
        }
        todo, phones, words = (
            d / f"english_{n}.jsonl" for n in ("in", "phones", "words")
        )
        write_jsonl(todo, [{"id": i, "audio": r["audio"]} for i, r in clips.items()])
        if not phones.exists():
            part = phones.with_suffix(".part")
            run("asr_english", "hear.py", todo, part)
            part.rename(phones)
        if not words.exists():
            from samleng.eval.english import transcribe_english

            texts = transcribe_english(
                [r["audio"] for r in clips.values()], max_new_tokens=60
            )
            write_jsonl(
                words,
                [{"id": i, "text": t} for i, t in zip(clips, texts, strict=True)],
            )
        said = {r["id"]: text_classes(r["text"]) for r in read_jsonl(words)}
        sounds = {r["id"]: phone_classes(r["text"]) for r in read_jsonl(phones)}
        out = []
        for i, r in clips.items():
            if i not in said or i not in sounds:
                continue
            scores = {
                w: round(min(luck(w, said[i]), luck(w, sounds[i])), 3)
                for w in sorted(english_words(r["text"], keep_case=True))
                if word_phones(w)
            }
            out.append({"id": i, "luck": scores})
        write_jsonl(d / "english.jsonl", out)
        every = [v for r in out for v in r["luck"].values()]
        share = sum(v < HEARD_BELOW for v in every) / max(len(every), 1)
        print(f"{batch}: {len(out)} clips, {len(every)} words, {share:.0%} heard")


if __name__ == "__main__":
    main()

"""Add new lively teacher batches to a training manifest, in the spellings the live voice is served.

uv run python scripts/add_takes.py BASE.jsonl v16g v16h v17g --out outputs/train/<run>/manifest.jsonl

Where a batch has english.jsonl (scripts/english_takes.py), a take is left out when one of its
English words was not heard. --skip-words leaves out words the teacher says badly, --skip-takes
single takes (a file with one "<batch>/<id>" per line).
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from samleng.data import ear_rejected, english_words, training_rows
from samleng.eval.english_sounds import HEARD_BELOW
from samleng.paths import OUTPUT_DIR, ROOT
from samleng.prosody import style_tag
from samleng.runners import read_jsonl, write_jsonl
from samleng.text import EN_KM, respell, train_words


def unheard(batch: Path) -> set[str]:
    f = batch / "english.jsonl"
    rows = read_jsonl(f) if f.exists() else []
    return {r["id"] for r in rows if any(v >= HEARD_BELOW for v in r["luck"].values())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("batches", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip-words", nargs="*", default=[])
    ap.add_argument("--skip-takes", type=Path)
    args = ap.parse_args()
    skip = set()
    if args.skip_takes:
        skip = ear_rejected(args.skip_takes.read_text("utf-8").splitlines())

    split = json.loads(
        (ROOT / "bench" / "khmertts_bench_v1_mixed_split.json").read_text()
    )
    table = json.loads((ROOT / "texts" / "voice_respell.json").read_text("utf-8"))
    takes, skipped = [], Counter()
    for batch in args.batches:
        folder = OUTPUT_DIR / "distill" / batch
        bad = unheard(folder)
        for r in read_jsonl(folder / "manifest.jsonl"):
            if r["id"] in bad and "reject" not in r:
                skipped["not heard"] += 1
                continue
            if f"{batch}/{r['id']}" in skip:
                skipped["take"] += 1
                continue
            if english_words(r["text"]) & set(args.skip_words):
                skipped["word"] += 1
                continue
            takes.append(r | {"batch": batch, "id": r["id"] + batch[-1]})
    new, dropped = training_rows(
        takes, {**EN_KM, **train_words()}, set(split["banned"])
    )
    new = [r | {"text": style_tag(respell(r["text"], table), "lively")} for r in new]
    rows = read_jsonl(args.base) + new
    ids = Counter(r["id"] for r in rows)
    if clash := [i for i, n in ids.items() if n > 1]:
        raise SystemExit(f"duplicate ids: {clash[:5]}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out, rows)
    print(
        f"{len(rows)} rows, {len(new)} new from {len({r['audio'] for r in new})} clips, "
        f"checks left out {dict(dropped)}, skipped {dict(skipped)}"
    )


if __name__ == "__main__":
    main()

"""Build the sentences VoxCPM2 reads in sengtha's voice (Phase 2 distillation).

uv run python scripts/distill_text.py                # v1: 500 mixed + 1,000 OpenSLR sentences
uv run python scripts/distill_text.py --version v2   # v2: new mixed + numbers + unused OpenSLR
uv run python scripts/distill_text.py --version v3   # v3: Khmer Wikipedia sentences
uv run python scripts/distill_text.py --version v5   # v5: conversation, maths, word drills
uv run python scripts/distill_text.py --version v6   # v6: weak words, repeat sign, English
uv run python scripts/distill_text.py --version v7   # v7: words common in real speech, rare in ours
uv run python scripts/distill_text.py --version v8   # v8: approved English words seen at most twice
uv run python scripts/distill_text.py --version v9   # v9: live-tutor register
uv run python scripts/distill_text.py --version v10  # v10: maths tutoring
Writes outputs/distill/<version>/tts_in.jsonl ({"id", "source", "text"}), ready for the VoxCPM2 runner.
"""

import argparse
import json
import random
from collections import Counter

from samleng.bench import load_bench
from samleng.data import LeakCheck, distill_problems
from samleng.paths import OUTPUT_DIR, ROOT
from samleng.runners import read_jsonl, write_jsonl
from samleng.text import verbalize

# version -> (source, file under texts/, id prefix); earlier versions' OpenSLR rows are skipped.
TEXTS = {
    "v1": [("mixed_v1", "distill_mixed_v1.txt", "mix")],
    "v2": [
        ("mixed_v2", "distill_mixed_v2.txt", "mix2"),
        ("numbers_v2", "distill_numbers_v2.txt", "num2"),
    ],
    # scripts/wiki_text.py; OpenSLR is used up after v2.
    "v3": [
        ("wiki_v3", "distill_wiki_v3.txt", "wiki3"),
        ("mixed_acr_v3", "distill_acronyms_v3.txt", "acr3"),
    ],
    # Tutoring-style sentences (what AI-tutor says): praise, math, science, Khmer, English words.
    "v4": [
        ("tutor_v4", "distill_tutor_v4.txt", "tut4"),
        ("mixed_tutor_v4", "distill_mixed_tutor_v4.txt", "mtut4"),
    ],
    # Conversation: short replies, questions, everyday talk; templated maths and word drills
    # (scripts/tutor_text.py).
    "v5": [
        ("short_v5", "distill_short_v5.txt", "short5"),
        ("questions_v5", "distill_questions_v5.txt", "q5"),
        ("talk_v5", "distill_talk_v5.txt", "talk5"),
        ("numbers_v5", "distill_maths_v5.txt", "num5"),
        ("mixed_v5", "distill_mixed_v5.txt", "mix5"),
    ],
    # Weak words: rare words the student misreads, repeat sign, small words, numbers, English.
    "v6": [
        ("words_v6", "distill_words_v6.txt", "words6"),
        ("mixed_v6", "distill_mixed_v6.txt", "mix6"),
    ],
    # Everyday words common in real Khmer speech transcripts but rare in our training text.
    "v7": [("words_v7", "distill_words_v7.txt", "words7")],
    "v8": [("mixed_v8", "distill_mixed_v8.txt", "mix8")],
    # Live-tutor register (ចាស, កូន, អ្នកគ្រូ): feedback, hints and questions as the tutor speaks.
    "v9": [("tutor_v9", "distill_tutor_v9.txt", "tut9")],
    # Maths tutoring: place value (ខ្ទង់), carrying (ត្រា), ឥឡូវ + verb, ត្រឹមហ្នឹង, បូក/ដក.
    "v10": [("math_v10", "distill_tutor_math_v10.txt", "math10")],
    # Words the owner heard said unclearly (ក្រដាស, ឫសការ៉េ…) + maths questions starting with ពីរ.
    "v11": [("hard_v11", "distill_hard_v11.txt", "hard11")],
    # Words the live tutor says that our training text has (almost) never had (from prod transcripts).
    "v12": [("tutorwords_v12", "distill_tutorwords_v12.txt", "tw12")],
    # Maths number drills the owner heard said badly: ពីរ, ដប់X/ម្ភៃX before បូក/ដក/ស្មើ.
    "v13": [("numbers_v13", "distill_numbers_v13.txt", "num13")],
    # Words common in real Khmer speech but still rare in ours (sentences by Gemini, owner-checked).
    "v14": [("rare_v14", "distill_rare_v14.txt", "rare14")],
    # Grade 1-6 maths terms + words from real tutor calls, rare in our training text (Gemini, owner-checked).
    "v15": [("maths_v15", "distill_maths_v15.txt", "maths15")],
    # Approved English words people mix into spoken Khmer, brought to 5+ sentences each (Gemini, owner-checked).
    "v16": [("mixed_v16", "distill_mixed_v16.txt", "mix16")],
    # Scam-check words the owner heard said badly: ឆែកសិន, KHQR, តំណ, ប្រយ័ត្ន (scored on checksen_test.txt).
    "v17": [("checksen_v17", "distill_checksen_v17.txt", "cs17")],
    # Everyday storytelling as people speak it, the register the owner found least native.
    "v18": [("story_v18", "distill_story_v18.txt", "st18")],
    # More everyday speech, with KHQR, screenshot, ឯកសារ and មូលហេតុ, which the owner heard said badly.
    "v19": [("everyday_v19", "distill_everyday_v19.txt", "ev19")],
    # Words the voice says badly and our text rarely has: សម័ង្ស, សមមូល, ពហុកោណ, ផលចែក, គូសរង្វង់, ប្រាក់អាប់, nice.
    "v20": [("words_v20", "distill_words_v20.txt", "wd20")],
    # Common words our text (almost) never had: Khmer from real speech, and English people mix in.
    "v21": [
        ("unseen_v21", "distill_unseen_v21.txt", "un21"),
        ("mixed_v21", "distill_mixed_v21.txt", "mix21"),
    ],
    # The rest of the same lists.
    "v22": [
        ("unseen_v22", "distill_unseen_v22.txt", "un22"),
        ("mixed_v22", "distill_mixed_v22.txt", "mix22"),
    ],
    "v23": [
        ("unseen_v23", "distill_unseen_v23.txt", "un23"),
        ("mixed_v23", "distill_mixed_v23.txt", "mix23"),
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--openslr",
        type=int,
        help="OpenSLR sentences to add (v1: 1000, later: all unused)",
    )
    ap.add_argument("--version", default="v1", choices=TEXTS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    bench = ROOT / "bench" / "khmertts_bench_v1.jsonl"
    leak = LeakCheck([it.text for it in load_bench(bench)])
    split = json.loads(
        (ROOT / "bench" / "khmertts_bench_v1_mixed_split.json").read_text()
    )
    banned = set(split["banned"])

    rows = []
    for source, name, prefix in TEXTS[args.version]:
        lines = (ROOT / "texts" / name).read_text(encoding="utf-8").splitlines()
        for i, text in enumerate((t.strip() for t in lines if t.strip()), 1):
            if problems := distill_problems(text, leak, banned):
                raise SystemExit(f"texts/{name} line {i}: {problems}: {text}")
            rows.append(
                {"id": f"{prefix}-{i:03d}", "source": source, "text": verbalize(text)}
            )

    used = set()
    for version in list(TEXTS)[: list(TEXTS).index(args.version)]:
        used |= {
            r["id"]
            for r in read_jsonl(OUTPUT_DIR / "distill" / version / "tts_in.jsonl")
        }

    manifest = read_jsonl(OUTPUT_DIR / "data" / "openslr42" / "manifest.jsonl")
    slr = [
        r
        for r in manifest
        if "reject" not in r and not distill_problems(r["raw_text"], leak, banned)
    ]
    random.Random(args.seed).shuffle(slr)
    slr = [r for r in slr if f"slr-{r['id']}" not in used]
    n = args.openslr or (1000 if args.version == "v1" else len(slr))
    rows += [
        {"id": f"slr-{r['id']}", "source": "openslr42", "text": r["text"]}
        for r in slr[:n]
    ]

    out = OUTPUT_DIR / "distill" / args.version / "tts_in.jsonl"
    if out.exists():
        # Teacher audio is generated from this file; the OpenSLR pool may have changed since.
        raise SystemExit(
            f"{out} exists: it is frozen once generated, delete it by hand"
        )
    write_jsonl(out, rows)
    print(dict(Counter(r["source"] for r in rows)), "->", out)


if __name__ == "__main__":
    main()

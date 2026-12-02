"""Compare two sets of scored eval folders (same checkpoint, different synthesis settings).

  uv run python scripts/compare_synth.py --a distill_v7_takes2/2000 distill_v7_takes2_seed1/2000 \
      --b distill_v7_takes2_e125c4_seed0/2000 distill_v7_takes2_e125c4_seed1/2000 --out FILE.md

Each set is seed-averaged per sentence (mixed CER); prints category medians, the paired test
and the error rate per fifth of the sentence (Khmer-only categories).
"""

import argparse
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from samleng.eval.cer import mixed_cer, normalize_khmer
from samleng.eval.report import category_medians, paired, seed_average

EVAL = Path("outputs/train/eval")
KHMER_ONLY = ("pure", "names", "numbers", "long")


def fifths(frames: list[pd.DataFrame]) -> list[float]:
    """Edit operations per reference character, by fifth of the sentence (%)."""
    err, tot = [0.0] * 5, [0] * 5
    for df in frames:
        for r in df[df.category.isin(KHMER_ONLY)].itertuples():
            a, b = normalize_khmer(str(r.ref)), normalize_khmer(str(r.hyp))
            if not a:
                continue
            pos = [0] * len(a)
            ops = SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
            for op, i1, i2, j1, j2 in ops:
                if op == "equal":
                    continue
                if i2 > i1:
                    for k in range(i1, i2):
                        pos[k] += 1
                else:
                    pos[min(i1, len(a) - 1)] += j2 - j1
            for k, p in enumerate(pos):
                err[k * 5 // len(a)] += p
                tot[k * 5 // len(a)] += 1
    return [round(100 * e / t, 1) for e, t in zip(err, tot, strict=True)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--a", nargs="+", required=True, help="eval folders under outputs/train/eval"
    )
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--labels", nargs=2, default=["a", "b"])
    ap.add_argument("--out")
    args = ap.parse_args()

    sets = {}
    for label, dirs in zip(args.labels, (args.a, args.b), strict=True):
        frames = [pd.read_csv(EVAL / d / "results.csv") for d in dirs]
        sets[label] = (frames, seed_average(frames, mixed_cer))
    medians = pd.DataFrame({k: category_medians(avg) for k, (_, avg) in sets.items()}).T
    (fa, a), (fb, b) = sets.values()
    pace = sum(f.seconds.sum() for f in fb) / sum(f.seconds.sum() for f in fa)
    rows = [
        {"category": c or "ALL"} | paired(b, a, c)
        for c in (None, *KHMER_ONLY, "mixed_unseen")
    ]
    text = (
        f"# {args.labels[1]} vs {args.labels[0]}\n\n"
        f"Seeds: {len(fa)} vs {len(fb)}. Duration {args.labels[1]} / {args.labels[0]}: "
        f"{pace:.3f}.\n\nMedian per-sentence error (%), seed-averaged:\n\n"
        + medians.to_markdown()
        + f"\n\n## Paired ({args.labels[1]} better / worse per sentence)\n\n"
        + pd.DataFrame(rows).to_markdown(index=False)
        + "\n\n## Errors per fifth of the sentence (Khmer-only, % of characters)\n\n"
        + pd.DataFrame(
            {k: fifths(f) for k, (f, _) in sets.items()}, index=[1, 2, 3, 4, 5]
        ).T.to_markdown()
        + "\n"
    )
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

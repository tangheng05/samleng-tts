"""Keep only the best teacher takes of a training manifest (samleng.data.best_takes).

uv run python scripts/best_takes.py outputs/train/a/manifest.jsonl outputs/train/b/manifest.jsonl
"""

import argparse
from pathlib import Path

from samleng.data import best_takes
from samleng.runners import read_jsonl, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--max-cer", type=float, default=0.05)
    args = ap.parse_args()

    rows = read_jsonl(args.manifest)
    kept = best_takes(rows, args.max_cer)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out, kept)
    for name, part in (("before", rows), ("after", kept)):
        clips = {r["audio"]: r["seconds"] for r in part}
        print(
            f"{name}: {len(part)} rows, {len({r['text'] for r in part})} texts, "
            f"{sum(clips.values()) / 3600:.1f} h"
        )


if __name__ == "__main__":
    main()

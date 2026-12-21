"""Rewrite Khmer drafts into natural, native Khmer with a cheap Gemini model.

uv run python scripts/km_native.py ops/site_log.jsonl --last 4 [--write]
Each JSON line needs en (title, text) and km (title, text); prints old vs new, --write saves in place.
"""

import argparse
import json
from pathlib import Path

from samleng.km_native import api_key, rewrite


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--last", type=int, default=1)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    if not (key := api_key()):
        raise SystemExit("GEMINI_API_KEY not set")
    rows = [
        json.loads(line) for line in args.path.read_text().splitlines() if line.strip()
    ]
    for row in rows[-args.last :]:
        new = rewrite(row["en"], row["km"], key)
        print(
            f"- {row['km']['title']}\n+ {new['title']}\n- {row['km']['text']}\n+ {new['text']}\n"
        )
        row["km"] = new
    if args.write:
        args.path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()

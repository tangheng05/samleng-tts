"""Render a JSONL of {id, text} through serve.Voice, the exact tutor server path."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from serve import Voice


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("out", type=Path)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--length-scale", type=float, default=1.2)
    ap.add_argument("--styled", action="store_true")
    ap.add_argument("--styles", help="JSON overrides per phrase kind (samleng.prosody)")
    ap.add_argument(
        "--style-tag", help="style label the model was trained with: lively"
    )
    ap.add_argument("--phrase-pauses", action="store_true")
    ap.add_argument(
        "--result-pauses",
        action="store_true",
        help="with --phrase-pauses: a breath before a worked result (ប្រាំ | បានកៅសិប)",
    )
    args = ap.parse_args()
    voice = Voice(
        args.checkpoint,
        args.config,
        args.length_scale,
        4,
        0.5,
        args.styled,
        args.styles,
        args.style_tag,
        args.phrase_pauses,
        args.result_pauses,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    rows = Path(args.manifest).read_text(encoding="utf-8").splitlines()
    for row in map(json.loads, filter(None, rows)):
        t = time.time()
        (args.out / f"{row['id']}.wav").write_bytes(voice.wav(row["text"]))
        print(row["id"], f"{time.time() - t:.2f}s", flush=True)


if __name__ == "__main__":
    main()

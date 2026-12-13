"""Rewrite Khmer drafts into natural, native Khmer with a cheap Gemini model (owner's ear stays final).

uv run python scripts/km_native.py ops/site_log.jsonl --last 4 [--write]
Each JSON line needs en (title, text) and km (title, text); prints old vs new, --write saves in place.
"""

import argparse
import json
import os
import urllib.request
from pathlib import Path

MODEL = "gemini-3.1-flash-lite"
PROMPT = """You are a native Khmer writer from Phnom Penh. Below is an English text and a Khmer draft of it,
written for the public lab log of a Khmer text-to-speech project. Rewrite the Khmer so it reads like
a native speaker wrote it: natural, plain, friendly, not a word-by-word translation, not formal government
style. Keep every fact and number (write numbers with Khmer digits), keep Khmer example words exactly as
written, keep "AI" and units like semitone as they are. Return JSON: {"title": "...", "text": "..."}.

English title: {title}
English text: {text}
Khmer draft title: {km_title}
Khmer draft text: {km_text}"""


def key() -> str:
    if k := os.environ.get("GEMINI_API_KEY"):
        return k
    for line in Path(".env").read_text().splitlines():
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("GEMINI_API_KEY not set")


def native(entry: dict) -> dict:
    prompt = (
        PROMPT.replace("{title}", entry["en"]["title"])
        .replace("{text}", entry["en"]["text"])
        .replace("{km_title}", entry["km"]["title"])
        .replace("{km_text}", entry["km"]["text"])
    )
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.3,
        },
    }
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": key()},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.load(r)
    return json.loads(out["candidates"][0]["content"]["parts"][0]["text"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--last", type=int, default=1)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    rows = [
        json.loads(line) for line in args.path.read_text().splitlines() if line.strip()
    ]
    for row in rows[-args.last :]:
        new = native(row)
        print(
            f"- {row['km']['title']}\n+ {new['title']}\n- {row['km']['text']}\n+ {new['text']}\n"
        )
        row["km"] = {"title": new["title"], "text": new["text"]}
    if args.write:
        args.path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()

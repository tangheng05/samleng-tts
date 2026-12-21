"""Rewrite Khmer drafts into natural, native Khmer with a cheap Gemini model."""

import hashlib
import json
import os
import urllib.request
from pathlib import Path

MODEL = "gemini-3.1-flash-lite"
PROMPT = """You are a native Khmer writer from Phnom Penh. Below is an English text and a Khmer draft of it,
written for the public page of a Khmer text-to-speech project. Rewrite the Khmer so it reads like
a native speaker wrote it: natural, plain, friendly, not a word-by-word translation, not formal government
style. Keep every fact and number (write numbers with Khmer digits; write dates in full as
ថ្ងៃទី… ខែ… ឆ្នាំ…), keep Khmer example words exactly as written, keep "AI" and units like semitone
as they are. Return JSON with the same keys as the draft, each holding the rewritten Khmer.

English: {en}
Khmer draft: {km}"""


def api_key(env: Path = Path(".env")) -> str | None:
    if k := os.environ.get("GEMINI_API_KEY"):
        return k
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip()
    return None


def rewrite(en: dict, km: dict, key: str) -> dict:
    """Gemini's native version of `km` (same keys), given its English `en`."""
    prompt = PROMPT.replace("{en}", json.dumps(en, ensure_ascii=False)).replace(
        "{km}", json.dumps(km, ensure_ascii=False)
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
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.load(r)
    new = json.loads(out["candidates"][0]["content"]["parts"][0]["text"])
    if set(new) != set(km) or not all(
        isinstance(v, str) and v.strip() for v in new.values()
    ):
        raise ValueError(f"unexpected reply: {new}")
    return new


class Native:
    """Cached rewrites: each draft goes to Gemini once; without a key or on an error the draft is kept."""

    def __init__(self, cache: Path, key: str | None):
        self.cache, self.key = cache, key
        self.done = (
            json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
        )

    def __call__(self, en: dict, km: dict) -> dict:
        h = hashlib.sha256(
            json.dumps([en, km], ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        if h not in self.done:
            if not self.key:
                return km
            try:
                self.done[h] = rewrite(en, km, self.key)
            except Exception:
                return km
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            self.cache.write_text(
                json.dumps(self.done, ensure_ascii=False, indent=1), encoding="utf-8"
            )
        return self.done[h]

"""Phones heard in each clip of a JSONL manifest: wav2vec2, IPA symbols separated by spaces.

uv run python hear.py in.jsonl out.jsonl    # {"id", "audio"} -> {"id", "text"}
"""

import argparse
import json
import os

# The model is public; an expired saved login would make the download fail.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import librosa
import torch
from huggingface_hub import hf_hub_download
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"
REVISION = "0c380a877907192512147c466ead03055f200cad"
SR = 16000


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("out")
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    # The tokenizer class needs espeak installed; decoding only needs the vocabulary.
    with open(
        hf_hub_download(MODEL, "vocab.json", revision=REVISION), encoding="utf-8"
    ) as f:
        symbol = {i: s for s, i in json.load(f).items()}
    prep = Wav2Vec2FeatureExtractor.from_pretrained(MODEL, revision=REVISION)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL, revision=REVISION).to(device).eval()
    with open(args.manifest, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    with open(args.out, "w", encoding="utf-8") as f:
        for it in items:
            y, _ = librosa.load(it["audio"], sr=SR)
            x = prep(y, sampling_rate=SR, return_tensors="pt").input_values.to(device)
            ids = torch.unique_consecutive(model(x).logits[0].argmax(-1)).tolist()
            text = " ".join(s for i in ids if not (s := symbol[i]).startswith("<"))
            f.write(
                json.dumps({"id": it["id"], "text": text}, ensure_ascii=False) + "\n"
            )


if __name__ == "__main__":
    main()

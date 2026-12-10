"""Synthesize with a Coqui VITS checkpoint (sengtha's PyTorch weights, or our fine-tunes).

Input lines: {"id": ..., "text": ...}. Writes <out_dir>/<id>.wav and <out_dir>/results.jsonl
with {"id", "audio", "seconds", "gen_seconds"} per line.

  uv run python synthesize.py manifest.jsonl out_dir                     # sengtha base
  uv run python synthesize.py manifest.jsonl out_dir --checkpoint X.pth --config config.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from TTS.utils.synthesizer import Synthesizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

REPO = "sengtha/khmer-tts-female-v2"
REV = "c6fde511a839c4f20cdce96e2a35735d493030d2"
# The v3 ONNX we benchmark bakes these in; match them so both paths sound alike.
LENGTH_SCALE, NOISE_SCALE, NOISE_SCALE_DP = 1.15, 0.5, 0.6


def styled(synth, text: str, sr: int, seed: int, styles=None, wrap=str) -> np.ndarray:
    """Phrase by phrase as the tutor server speaks: speed, pitch shape, a pause per phrase kind."""
    from delivery import shape, trim

    from samleng.prosody import STYLES, plan

    model, parts = synth.tts_model, []
    for phrase, style in plan(text, styles or STYLES) or [(text, None)]:
        if style:
            model.length_scale = style.length_scale
        torch.manual_seed(seed)
        wav = np.asarray(
            synth.tts(wrap(phrase), split_sentences=False), dtype=np.float32
        )
        wav = trim(wav, sr)
        if style:
            wav = shape(wav, sr, style.pitch_range, style.pitch_shift, style.end_lift)
        pause = style.pause_after if style else 0.2
        parts += [wav, np.zeros(int(sr * pause), dtype=np.float32)]
    return np.concatenate(parts[:-1])


def carried(w: torch.Tensor) -> torch.Tensor:
    """Whole frames per token from fractional ones, rounding the running total so no time is added."""
    total = torch.round(torch.cumsum(w, dim=-1))
    return torch.diff(total, dim=-1, prepend=torch.zeros_like(total[..., :1]))


QUIET = set(" .,!?។៕៖")


def edge_factors(chars: list[str], factor: float, n: int) -> list[float]:
    """Duration multipliers that slow the first and last n spoken characters (and blanks between them)."""
    spoken = [i for i, c in enumerate(chars) if c not in QUIET and c != "<BLNK>"]
    out = [1.0] * len(chars)
    if factor == 1.0 or n <= 0 or not spoken:
        return out
    head, tail = spoken[:n][-1], spoken[-n:][0]
    for i in range(spoken[0], head + 1):
        out[i] = factor
    for i in range(tail, spoken[-1] + 1):
        out[i] = factor
    return out


def hook_durations(model, carry: bool, edge: float, edge_chars: int) -> None:
    """Make model.inference use our own frame counts: carried rounding and/or slower sentence edges."""
    infer = model.inference
    chars = model.tokenizer.characters

    @torch.inference_mode()
    def inference(x, aux_input=None):
        aux = dict(aux_input or {})
        if aux.get("durations") is None:
            g = model._get_speaker_conditioning(aux, "emb_g", normalize_embedding=False)
            g_dp = g if model.args.condition_dp_on_speaker else None
            h, _, _, x_mask = model.text_encoder(x, model._set_x_lengths(x, aux))
            if model.args.use_sdp:
                logw = model.duration_predictor(
                    h,
                    x_mask,
                    g=g_dp,
                    reverse=True,
                    noise_scale=model.inference_noise_scale_dp,
                )
            else:
                logw = model.duration_predictor(h, x_mask, g=g_dp)
            w = torch.exp(logw) * x_mask * model.length_scale
            if edge != 1.0:
                ids = x[0].tolist()
                names = [
                    "<BLNK>" if i == chars.blank_id else chars.id_to_char(i)
                    for i in ids
                ]
                w = w * torch.tensor(
                    edge_factors(names, edge, edge_chars), dtype=w.dtype
                )
            aux["durations"] = (carried(w) if carry else w).squeeze(0)
        return infer(x, aux)

    model.inference = inference


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("out_dir")
    ap.add_argument("--checkpoint")
    ap.add_argument("--config")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--length-scale",
        type=float,
        default=LENGTH_SCALE,
        help="higher = slower speech",
    )
    ap.add_argument("--noise-scale", type=float, default=NOISE_SCALE)
    ap.add_argument(
        "--noise-scale-dp",
        type=float,
        default=NOISE_SCALE_DP,
        help="randomness of the timing; lower = steadier rhythm",
    )
    ap.add_argument(
        "--durations",
        choices=("ceil", "carry"),
        default="ceil",
        help="frames per token: round each up (Coqui) or round the running total",
    )
    ap.add_argument(
        "--edge-slow",
        type=float,
        default=1.0,
        help="slow the first and last --edge-chars spoken characters by this factor",
    )
    ap.add_argument("--edge-chars", type=int, default=4)
    ap.add_argument(
        "--phonemes",
        action="store_true",
        help="read one symbol per phoneme (models trained with train.py --phonemes)",
    )
    ap.add_argument(
        "--styled",
        action="store_true",
        help="tutor delivery per phrase (samleng.prosody): own speed, pitch range and offset",
    )
    ap.add_argument("--styles", help="JSON overrides for --styled, per phrase kind")
    ap.add_argument(
        "--style-tag", help="style label the model was trained with: lively"
    )
    args = ap.parse_args()

    ckpt = args.checkpoint or hf_hub_download(REPO, "best_model.pth", revision=REV)
    cfg = args.config or hf_hub_download(REPO, "config.json", revision=REV)
    synth = Synthesizer(tts_checkpoint=ckpt, tts_config_path=cfg, use_cuda=False)
    model = synth.tts_model
    model.length_scale = args.length_scale
    model.inference_noise_scale = args.noise_scale
    model.inference_noise_scale_dp = args.noise_scale_dp
    if args.durations == "carry" or args.edge_slow != 1.0:
        hook_durations(
            model, args.durations == "carry", args.edge_slow, args.edge_chars
        )
    sr = synth.output_sample_rate

    speak = str
    styles = None
    if args.styled:
        from samleng.prosody import load_styles

        styles = load_styles(args.styles)
    if args.phonemes:
        from phon import to_codes as speak
    if args.style_tag:
        from samleng.prosody import style_tag

        base = speak
        speak = lambda t: style_tag(base(t), args.style_tag)  # noqa: E731
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    with open(out_dir / "results.jsonl", "w", encoding="utf-8") as out:
        for it in items:
            torch.manual_seed(args.seed)
            t = time.time()
            if args.styled:
                wav = styled(synth, it["text"], sr, args.seed, styles, speak)
            else:
                wav = np.asarray(
                    synth.tts(speak(it["text"]), split_sentences=False),
                    dtype=np.float32,
                )
            gen = time.time() - t
            path = out_dir / f"{it['id']}.wav"
            sf.write(path, wav, sr)
            row = {
                "id": it["id"],
                "audio": str(path),
                "seconds": len(wav) / sr,
                "gen_seconds": gen,
            }
            out.write(json.dumps(row) + "\n")
            print(f"{it['id']}: {row['seconds']:.1f}s audio in {gen:.2f}s", flush=True)


if __name__ == "__main__":
    main()

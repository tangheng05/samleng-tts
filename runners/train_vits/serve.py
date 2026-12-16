"""HTTP server for the AI tutor's read-aloud: POST /synthesize {"text", "language"} -> audio/wav.

  uv run --with "tha>=0.1.4" python serve.py --checkpoint X.pth --config config.json [--port 8765]

Text arrives raw (digits, symbols, emoji, list lines); the samleng front end spells it out.
"""

import argparse
import ctypes
import io
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from TTS.utils.synthesizer import Synthesizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from delivery import shape, trim

from samleng.prosody import STYLES, join_praise, load_styles, plan, style_tag
from samleng.text import join_khmer_words, khmer_script, respell

KHMER = re.compile(r"[ក-៿]")
SENTENCE_END = re.compile(r"(?<=[។?!៕])\s*|\n+")
LIST_MARK = re.compile(r"^\s*(?:[-•*]|\d+[.)])\s+", re.M)
MINUS = re.compile(r"(?<=[\d០-៩])\s+-\s+(?=[\d០-៩])")
EMOJI = re.compile(r"[\U0001F000-\U0001FAFF☀-➿️‍]")
SYMBOLS = {
    "+": " បូក ",
    "−": " ដក ",
    "×": " គុណ ",
    "÷": " ចែក ",
    "=": " ស្មើ ",
    "<": " តូចជាង ",
    ">": " ធំជាង ",
}
PAUSE_S = 0.2
RESPELL = json.loads(
    (Path(__file__).resolve().parents[2] / "texts/voice_respell.json").read_text()
)


def sentences(text: str) -> list[str]:
    text = EMOJI.sub("", LIST_MARK.sub("", text))
    text = MINUS.sub(" ដក ", text)
    for sym, word in SYMBOLS.items():
        text = text.replace(sym, word)
    return [s.strip() for s in SENTENCE_END.split(text) if s and KHMER.search(s)]


class Voice:
    def __init__(
        self,
        checkpoint: str,
        config: str,
        length_scale: float,
        threads: int,
        noise_scale: float = 0.5,
        styled: bool = True,
        styles: str | None = None,
        tag: str | None = None,
        phrases: bool = False,
        results: bool = False,
    ):
        self.styled = styled
        self.phrases = phrases
        self.results = results
        self.tag = tag
        self.styles = load_styles(styles) if styles else STYLES
        self.length_scale = length_scale
        torch.set_num_threads(threads)
        self.synth = Synthesizer(
            tts_checkpoint=checkpoint, tts_config_path=config, use_cuda=False
        )
        model = self.synth.tts_model
        model.length_scale = length_scale
        model.inference_noise_scale = noise_scale
        model.inference_noise_scale_dp = 0.0
        self.sr = self.synth.output_sample_rate
        self.lock = threading.Lock()
        self.last = 0.0

    def keep_warm(self, every: float) -> None:
        # Under training memory pressure an idle server gets paged out (first reply 1-3 s).
        while True:
            if time.time() - self.last >= every:
                self.wav("បាទ")
            time.sleep(every)

    def wav(self, text: str) -> bytes:
        gap = np.zeros(int(self.sr * PAUSE_S), dtype=np.float32)
        parts = []
        with self.lock:
            pieces = [
                piece
                for s in sentences(text)
                for piece in (plan(s, self.styles) if self.styled else [(s, None)])
            ]
            if self.styled:
                pieces = join_praise(pieces)
            for s, style in pieces:
                model = self.synth.tts_model
                model.length_scale = style.length_scale if style else self.length_scale
                torch.manual_seed(0)
                wav = self.synth.tts(
                    style_tag(
                        respell(
                            join_khmer_words(
                                khmer_script(s), self.phrases, self.results
                            ),
                            RESPELL,
                        ),
                        self.tag,
                    ),
                    split_sentences=False,
                )
                wav = trim(np.asarray(wav, dtype=np.float32), self.sr)
                if style:
                    wav = shape(
                        wav,
                        self.sr,
                        style.pitch_range,
                        style.pitch_shift,
                        style.end_lift,
                    )
                pause = style.pause_after if style else PAUSE_S
                parts += [wav, np.zeros(int(self.sr * pause), dtype=np.float32)]
            self.last = time.time()
        buf = io.BytesIO()
        sf.write(
            buf, np.concatenate(parts or [gap]), self.sr, format="WAV", subtype="PCM_16"
        )
        return buf.getvalue()


def pin(model: torch.nn.Module) -> int:
    """Drop the training-only discriminator and mlock the weights, so an idle server is
    not paged out (after 2 min idle: 0.35 s instead of 2.4 s). Returns MB pinned."""
    model.disc = None
    libc = ctypes.CDLL(None)
    done = 0
    for t in [*model.parameters(), *model.buffers()]:
        n = t.numel() * t.element_size()
        if n and libc.mlock(ctypes.c_void_p(t.data_ptr()), ctypes.c_size_t(n)) == 0:
            done += n
    return done >> 20


def handler(voice: Voice):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def reply(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            if code >= 400:
                # the request body may be unread: don't reuse this connection
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self.reply(200, b'{"ok": true}', "application/json")
            else:
                self.reply(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/synthesize":
                return self.reply(404, b"not found", "text/plain")
            try:
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                text = str(req["text"])[:2000]
            except (ValueError, KeyError, TypeError):
                return self.reply(400, b"bad request", "text/plain")
            if req.get("language") != "km" or not KHMER.search(text):
                return self.reply(422, b"Khmer text only", "text/plain")
            t = time.time()
            body = voice.wav(text)
            print(
                f"{time.strftime('%m-%d %H:%M:%S')} {len(text)} chars -> {len(body) / 2 / voice.sr:.1f}s audio in {time.time() - t:.2f}s",
                flush=True,
            )
            self.reply(200, body, "audio/wav")

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument(
        "--host",
        default="127.0.0.1",
        help="e.g. the Tailscale address, for the tutor server",
    )
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--length-scale", type=float, default=1.05)
    ap.add_argument(
        "--threads", type=int, default=1, help="1 is fastest when training uses the CPU"
    )
    ap.add_argument(
        "--keep-warm",
        type=float,
        default=10,
        help="seconds idle before a warm-up (0 = off)",
    )
    ap.add_argument("--noise-scale", type=float, default=0.5)
    ap.add_argument(
        "--plain",
        action="store_true",
        help="one speed and melody for everything, instead of the lively per-phrase delivery",
    )
    ap.add_argument("--styles", help="JSON overrides per phrase kind (samleng.prosody)")
    ap.add_argument(
        "--style-tag", help="style label the model was trained with: lively"
    )
    ap.add_argument(
        "--phrase-pauses",
        action="store_true",
        help="keep spaces that mark clauses (samleng.text.join_khmer_words)",
    )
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
        args.threads,
        args.noise_scale,
        not args.plain,
        args.styles,
        args.style_tag,
        args.phrase_pauses,
        args.result_pauses,
    )
    print(f"pinned {pin(voice.synth.tts_model)} MB of weights", flush=True)
    if args.keep_warm:
        threading.Thread(
            target=voice.keep_warm, args=(args.keep_warm,), daemon=True
        ).start()
    print(f"listening on {args.host}:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), handler(voice)).serve_forever()


if __name__ == "__main__":
    main()

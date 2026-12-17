"""Average the weights of several checkpoints of one run (often a little smoother than any single one).

  uv run python average.py out.pth ckpt_a.pth ckpt_b.pth [ckpt_c.pth ...] [--weights 0.7 0.3]

Keeps model weights only (no optimizer state), so the result is for synthesis, not resuming.
Load it with: synthesize.py --checkpoint out.pth --config <run folder>/config.json
"""

import argparse

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--weights", type=float, nargs="+")
    args = ap.parse_args()
    if len(args.checkpoints) < 2:
        raise SystemExit("give at least two checkpoints")
    w = args.weights or [1.0] * len(args.checkpoints)
    if len(w) != len(args.checkpoints):
        raise SystemExit("one weight per checkpoint")
    w = [x / sum(w) for x in w]

    ckpts = [
        torch.load(p, map_location="cpu", weights_only=False) for p in args.checkpoints
    ]
    first = ckpts[0]["model"]
    avg = {}
    for key, value in first.items():
        if torch.is_floating_point(value):
            avg[key] = sum(wi * c["model"][key] for wi, c in zip(w, ckpts, strict=True))
        else:
            avg[key] = value
    torch.save(
        {
            "config": ckpts[-1]["config"],
            "model": avg,
            "step": max(c["step"] for c in ckpts),
            "epoch": max(c.get("epoch", 0) for c in ckpts),
            "averaged_from": [str(p) for p in args.checkpoints],
            "weights": w,
        },
        args.out,
    )
    print(f"averaged {len(ckpts)} checkpoints -> {args.out}")


if __name__ == "__main__":
    main()

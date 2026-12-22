"""Fine-tune sengtha's VITS on a checked manifest: every row without `reject`.

  uv run python train.py MANIFEST OUT_DIR
  uv run python train.py MANIFEST OUT_DIR --continue-run OUT_DIR/<run folder>   # resume
  uv run python train.py MANIFEST OUT_DIR --limit 16 --epochs 1                 # smoke test

The data scripts decide what to keep. `--device mps` trains on the Apple GPU through
Accelerate (about 2.7x faster than CPU); every run can resume with `--continue-run`.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from schedule import lr_factor
from trainer import Trainer, TrainerArgs
from TTS.tts.configs.shared_configs import BaseDatasetConfig
from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.models import vits as vits_module
from TTS.tts.models.vits import Vits
from TTS.tts.utils.helpers import segment

REPO = "sengtha/khmer-tts-female-v2"
REV = "c6fde511a839c4f20cdce96e2a35735d493030d2"


class DeviceAwareTrainer(Trainer):
    """Coqui's trainer only moves training batches through Accelerate; do eval too."""

    def get_eval_dataloader(self, samples, *, verbose=True):
        loader = super().get_eval_dataloader(samples, verbose=verbose)
        return self.prepare_accelerate_loader(loader)

    plan: dict | None = None  # lr, lr_final, warmup, ema (schedule.json)
    ema: dict[str, torch.Tensor] | None = None

    def save_checkpoint(self) -> None:
        super().save_checkpoint()
        if self.ema:
            self.save_ema()
        torch.cuda.empty_cache()

    def save_ema(self) -> None:
        """Averaged generator weights as <run>/ema/checkpoint_<step>.pth, scored like any run folder."""
        folder = Path(self.output_path) / "ema"
        folder.mkdir(exist_ok=True)
        shutil.copy(Path(self.output_path) / "config.json", folder / "config.json")
        state = self._get_model().state_dict() | self.ema
        step = self.total_steps_done
        tmp = folder / "saving.tmp"
        torch.save(
            {
                "config": self.config.to_dict(),
                "model": {k: v.detach().cpu() for k, v in state.items()},
                "step": step,
                "epoch": self.epochs_done,
            },
            tmp,
        )
        tmp.rename(folder / f"checkpoint_{step}.pth")

    def load_ema(self) -> dict[str, torch.Tensor]:
        """The average to continue: the newest one saved up to this step, else the current weights."""
        weights = {
            k: v
            for k, v in self._get_model().named_parameters()
            if not k.startswith("disc.")
        }
        saved = {
            int(p.stem.split("_")[1]): p
            for p in (Path(self.output_path) / "ema").glob("checkpoint_*.pth")
        }
        steps = [s for s in saved if s <= self.total_steps_done]
        if steps:
            old = torch.load(saved[max(steps)], map_location="cpu", weights_only=False)
            return {k: old["model"][k].to(v.device) for k, v in weights.items()}
        return {k: v.detach().clone() for k, v in weights.items()}

    @torch.no_grad()
    def update_ema(self) -> None:
        for k, v in self._get_model().named_parameters():
            if k in self.ema:
                self.ema[k].lerp_(v.detach(), 1 - self.plan["ema"])

    def train_step(self, batch, batch_n_steps, *args, **kwargs):
        if self.plan:
            # Set here, not by the trainer's per-epoch scheduler: that one sometimes skipped the generator.
            factor = lr_factor(
                self.total_steps_done,
                self.config.epochs * batch_n_steps,
                self.plan["lr_final"],
                self.plan["warmup"],
            )
            for opt in self.optimizer:
                for group in opt.param_groups:
                    group["lr"] = self.plan["lr"] * factor
            if self.plan["ema"] and self.ema is None:
                self.ema = self.load_ema()
        out = super().train_step(batch, batch_n_steps, *args, **kwargs)
        if self.ema:
            self.update_ema()
        if torch.backends.mps.is_available() and self.total_steps_done % 25 == 0:
            # Batches grow from short to long clips; the cache reached 15.8 GB by the end of an epoch.
            torch.mps.empty_cache()
            gb = torch.mps.driver_allocated_memory() / 1e9
            print(f"     | > mps_gb: {gb:.1f}", flush=True)
        return out


def manifest_formatter(limit: int | None, phonemes: bool = False):
    if phonemes:
        from phon import to_codes

    def fmt(root_path, meta_file, **kwargs):
        samples = []
        with open(Path(root_path) / meta_file, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        for r in rows:
            if "reject" in r or "audio" not in r:
                continue
            samples.append(
                {
                    "text": to_codes(r["text"]) if phonemes else r["text"],
                    "audio_file": r["audio"],
                    "speaker_name": r.get("speaker", "spk"),
                    "root_path": str(Path(r["audio"]).parent),
                    "audio_unique_name": r["id"],
                }
            )
        return samples[:limit] if limit else samples

    return fmt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--continue-run", type=Path, help="run folder to resume")
    ap.add_argument("--save-step", type=int, default=1000)
    ap.add_argument(
        "--device",
        choices=["cpu", "mps"],
        default="cpu",
        help="mps: Apple GPU via Accelerate",
    )
    ap.add_argument("--limit", type=int, help="use only the first N clips")
    ap.add_argument(
        "--init", type=Path, help="start from this checkpoint instead of the base model"
    )
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument(
        "--lr-final",
        type=float,
        default=1.0,
        help="decay the learning rate every step so it ends at this fraction of --lr",
    )
    ap.add_argument(
        "--warmup",
        type=int,
        default=0,
        help="steps to ramp the learning rate up; a start from averaged weights has no optimizer state",
    )
    ap.add_argument(
        "--ema",
        type=float,
        default=0.0,
        help="also save a running average of the weights (e.g. 0.999) in <run>/ema",
    )
    ap.add_argument("--eval-clips", type=int, default=4)
    # Each loader worker is a separate process with its own memory; on a 16 GB Mac, 8 train
    # workers plus 4 eval workers got an eval worker killed at the end of the first epoch.
    ap.add_argument(
        "--workers", type=int, default=4, help="train data loader processes"
    )
    ap.add_argument(
        "--eval-workers",
        type=int,
        default=0,
        help="eval data loader processes (0 = load in the main process)",
    )
    ap.add_argument(
        "--even-slices",
        action="store_true",
        help="train the first and last frames of each clip as often as the middle ones",
    )
    ap.add_argument(
        "--phonemes",
        action="store_true",
        help="train on one symbol per phoneme (phon.py) instead of spelling",
    )
    args = ap.parse_args()
    if args.even_slices:
        vits_module.rand_segments = even_rand_segments

    config = VitsConfig()
    if args.continue_run:
        config.load_json(str(args.continue_run / "config.json"))
    else:
        config.load_json(hf_hub_download(REPO, "config.json", revision=REV))
        configure(config, args)
    config.epochs = args.epochs
    if args.continue_run:
        # The trainer re-reads the run's own config on resume, so a longer --epochs must be written there.
        saved = args.continue_run / "config.json"
        saved.write_text(
            json.dumps(
                json.loads(saved.read_text()) | {"epochs": args.epochs}, indent=4
            )
        )
    config.num_loader_workers = args.workers
    config.num_eval_loader_workers = args.eval_workers
    config.save_step = args.save_step
    # Checkpoints are ~1 GB each (optimizer state included).
    config.save_n_checkpoints = 3

    train, evals = load_tts_samples(
        config,
        eval_split=True,
        eval_split_size=config.eval_split_size,
        formatter=manifest_formatter(args.limit, args.phonemes),
    )
    # A clip can have two rows (English in both scripts): keep held-out audio out of training.
    held = {s["audio_file"] for s in evals}
    train = [s for s in train if s["audio_file"] not in held]
    print(f"{len(train)} train clips, {len(evals)} eval clips", flush=True)
    model = Vits.init_from_config(config)
    if args.continue_run:
        targs = TrainerArgs(continue_path=str(args.continue_run))
    else:
        start = str(args.init or hf_hub_download(REPO, "best_model.pth", revision=REV))
        targs = TrainerArgs(restore_path=start)
    # The trainer only knows CUDA; Accelerate is its route to Apple's GPU.
    targs.use_accelerate = args.device == "mps"
    if args.device == "mps":
        # Its cache frees after eval and each epoch are CUDA-only; without them MPS ran out of memory.
        torch.cuda.empty_cache = torch.mps.empty_cache
    out = str(args.continue_run or args.out_dir)
    trainer = DeviceAwareTrainer(
        targs, config, out, model=model, train_samples=train, eval_samples=evals
    )
    # A resumed run keeps the schedule it started with; older runs have none and keep their own.
    saved_plan = Path(trainer.output_path) / "schedule.json"
    if not args.continue_run:
        plan = {k: getattr(args, k) for k in ("lr", "lr_final", "warmup", "ema")}
        saved_plan.write_text(json.dumps(plan))
    if saved_plan.exists():
        trainer.plan = json.loads(saved_plan.read_text())
    trainer.fit()


def even_rand_segments(
    x: torch.Tensor,
    x_lengths: torch.Tensor,
    segment_size: int = 4,
    let_short_samples: bool = False,
    pad_short: bool = False,
):
    """Coqui's rand_segments, but every frame lands in a slice equally often.

    Uniform starts in [0, len - size] put frame 0 in a slice ~size times less often than a
    middle frame; starting in [1 - size, len - 1] and clamping evens that out.
    """
    lengths = x_lengths.clone()
    if let_short_samples:
        lengths[lengths < segment_size] = segment_size
    span = lengths + segment_size - 1
    start = (torch.rand(lengths.shape, device=x.device) * span).long() - (
        segment_size - 1
    )
    start = torch.minimum(start.clamp(min=0), lengths - segment_size)
    return segment(x, start, segment_size, pad_short=pad_short), start


def configure(config: VitsConfig, args: argparse.Namespace) -> None:
    config.datasets = [
        BaseDatasetConfig(
            path=str(args.manifest.parent), meta_file_train=args.manifest.name
        )
    ]
    config.output_path = str(args.out_dir)
    config.batch_size = config.eval_batch_size = args.batch_size
    config.lr_gen = config.lr_disc = args.lr
    config.lr_scheduler_gen_params = {"gamma": 1.0, "last_epoch": -1}
    config.lr_scheduler_disc_params = {"gamma": 1.0, "last_epoch": -1}
    config.mixed_precision = False
    config.eval_split_size = args.eval_clips
    config.test_sentences = []
    config.print_step = 1 if args.limit else 25


if __name__ == "__main__":
    main()

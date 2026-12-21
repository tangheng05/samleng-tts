"""Write the project page's live status file from the Mac mini's queue, training log and scores.

uv run python scripts/site_status.py --run distill_v2_clear --out outputs/site/status.json
"""

import argparse
import json
import time
from pathlib import Path

from samleng.km_native import Native, api_key
from samleng.paths import OUTPUT_DIR, ROOT
from samleng.site_status import (
    base_scores,
    build_status,
    champion_summary,
    is_run_log,
    job_info,
    lab_log,
    new_best_entries,
    parse_train_log,
    step_scores,
    voice_entries,
)

EVAL = OUTPUT_DIR / "train" / "eval"
# A log untouched this long means training is not running, whatever the queue says.
STALE_SECONDS = 15 * 60


def queue_state(jobs: Path, job: Path | None, info: dict, log: Path | None) -> str:
    paused = jobs / "PAUSED"
    if paused.exists() and not paused.read_text().startswith("HOLD"):
        return "paused"
    if job is None:
        return "idle"
    live = log is not None and log.stem == job.stem
    if live and time.time() - log.stat().st_mtime < STALE_SECONDS:
        return "training"
    return info.get("kind", "testing")


def training_log(logs: Path, run: str) -> tuple[Path, dict] | tuple[None, None]:
    """The newest queue log that trains `run`, with its parsed position."""
    for log in sorted(
        logs.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        text = log.read_text(errors="replace")
        if (
            "GLOBAL_STEP" in text
            and is_run_log(text, run)
            and (pos := parse_train_log(text))
        ):
            return log, pos
    return None, None


def activity(job: Path, info: dict, native: Native) -> dict:
    km = info.get("km")
    if km and info.get("en"):
        km = native({"text": info["en"]}, {"text": km})["text"]
    out = {"job": job.stem, "en": info.get("en"), "km": km}
    if " " in info.get("progress", ""):
        pattern, total = info["progress"].rsplit(" ", 1)
        out |= {"done": len(list(ROOT.glob(pattern))), "total": int(total)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run",
        help="run name under outputs/train/ when no job names one (default: the champion's run)",
    )
    ap.add_argument("--jobs", type=Path, default=Path.home() / "samleng-jobs")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--voices",
        type=Path,
        default=Path.home() / "samleng-ops" / "voice_history.jsonl",
    )
    ap.add_argument(
        "--km-cache",
        type=Path,
        default=Path.home() / "samleng-ops" / "km_native_cache.json",
    )
    args = ap.parse_args()
    native = Native(args.km_cache, api_key(ROOT / ".env"))
    job = next(iter(sorted((args.jobs / "running").glob("*.sh"))), None)
    info = job_info(job.read_text(errors="replace")) if job else {}
    champ = OUTPUT_DIR / "train" / "champion.json"
    state = json.loads(champ.read_text()) if champ.exists() else {}
    run = info.get("run") or args.run or state.get("run") or "distill_v2_clear"
    log, pos = training_log(args.jobs / "logs", run)
    status = build_status(
        pos,
        scores=step_scores(EVAL / run),
        base=base_scores(EVAL / "base" / "results.csv"),
        state=queue_state(args.jobs, job, info, log),
        run=run,
    )
    status["activity"] = activity(job, info, native) if job else None
    status["champion"] = champion_summary(state)
    auto = new_best_entries(state, ROOT / "web" / "audio" / "log") + voice_entries(
        args.voices, ROOT / "web" / "audio" / "log"
    )
    for e in auto:
        e["km"] = native(e["en"], e["km"])
    status["log"] = lab_log(ROOT / "ops" / "site_log.jsonl", auto)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(args.out)


if __name__ == "__main__":
    main()

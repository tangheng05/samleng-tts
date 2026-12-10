"""Per-phrase tutor delivery at playback: trim, then PSOLA pitch range/offset."""

import numpy as np

KEEP_S = 0.05


def trim(wav: np.ndarray, sr: int) -> np.ndarray:
    loud = np.flatnonzero(np.abs(wav) > 0.02)
    if not len(loud):
        return wav
    keep = int(sr * KEEP_S)
    return wav[max(0, loud[0] - keep) : loud[-1] + keep]


def shape(
    wav: np.ndarray, sr: int, pitch_range: float, shift: float, end_lift: float = 0.0
) -> np.ndarray:
    """Widen the melody around its median, move it by `shift` semitones and raise its
    last 40% by up to `end_lift` semitones, so the phrase does not fall away (PSOLA)."""
    import parselmouth
    from parselmouth.praat import call

    if pitch_range == 1.0 and shift == 0.0 and end_lift == 0.0:
        return wav
    snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=sr)
    manip = call(snd, "To Manipulation", 0.01, 120, 450)
    tier = call(manip, "Extract pitch tier")
    med = call(tier, "Get mean (curve)", 0, 0)
    if not med or med != med:
        return wav
    target = med * 2 ** (shift / 12)
    t0 = 0.6 * len(wav) / sr
    span = 0.4 * len(wav) / sr
    call(
        tier,
        "Formula",
        f"{target} * (self / {med}) ^ {pitch_range}"
        f" * 2 ^ ({end_lift} / 12 * max(0, (x - {t0}) / {span}))",
    )
    call([tier, manip], "Replace pitch tier")
    out = call(manip, "Get resynthesis (overlap-add)")
    return out.values[0].astype(np.float32)

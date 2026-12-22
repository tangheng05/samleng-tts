"""Learning rate per step: warm-up, then exponential decay to a fraction of the start."""


def lr_factor(step: int, total: int, final: float = 1.0, warmup: int = 0) -> float:
    ramp = min(1.0, (step + 1) / warmup) if warmup else 1.0
    return ramp * final ** min(1.0, step / max(1, total))

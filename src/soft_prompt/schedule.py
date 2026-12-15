"""Learning-rate schedule for soft-prompt training."""

from __future__ import annotations

import math


def cosine_lr(step: int, total_steps: int, peak_lr: float, min_lr: float) -> float:
    """Cosine decay from ``peak_lr`` at step 0 to ``min_lr`` at ``total_steps``.

    There is no warmup, matching the CSPD training recipe (0.03 to 0.003 over
    200 updates with Muon; 0.01 to 0.001 with AdamW).
    """
    if total_steps <= 0:
        return min_lr
    progress = min(max(step, 0), total_steps) / total_steps
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

"""Burst packet loss via two-state Gilbert-Elliot Markov model.

Literature note: low-rate *individual* losses barely help training —
bursty losses (several consecutive 20 ms frames) are what transfers to
real VoIP/call-center WER gains (Fernandez-Gallego & Toledano 2021/2022).
"""

import numpy as np


def gilbert_elliot_loss(
    x8: np.ndarray,
    rng: np.random.Generator,
    loss_rate: float,
    mean_burst: float,
    frame_ms: int = 20,
    plc: bool = False,
    sample_rate: int = 8000,
) -> tuple[np.ndarray, int]:
    """Zero (or conceal) frames following a Gilbert-Elliot process.

    plc=True imitates a trivial receiver-side concealment: repeat the last
    good frame with decay instead of inserting silence (real VoIP clients
    do PLC, so the model should see both flavors).
    """
    p_bg = 1.0 / mean_burst                       # Bad -> Good
    p_gb = loss_rate * p_bg / (1.0 - loss_rate)   # Good -> Bad
    flen = int(sample_rate * frame_ms / 1000)
    y = x8.copy()
    bad, lost = False, 0
    last_good = np.zeros(flen, dtype=x8.dtype)
    decay = 1.0
    for i in range(0, len(x8), flen):
        bad = (rng.random() < p_gb) if not bad else (rng.random() >= p_bg)
        frame = y[i:i + flen]
        if bad:
            lost += 1
            if plc:
                frame[:] = last_good[: len(frame)] * decay
                decay *= 0.5
            else:
                frame[:] = 0.0
        else:
            last_good[: len(frame)] = frame
            decay = 1.0
    return y, lost

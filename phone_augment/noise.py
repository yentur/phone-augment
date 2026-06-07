"""Noise bank, SNR mixing and synthetic telephone-line noise."""

import glob
import os

import numpy as np
import soundfile as sf
import soxr


class NoiseBank:
    """Directory of noise wav/flac files, lazily loaded and cached at target rate.

    Use real call-center background recordings here when you have them —
    in-domain noise is worth more than any public corpus.
    """

    def __init__(self, root: str, sample_rate: int = 16000, cache_max: int = 512):
        exts = ("*.wav", "*.flac", "*.ogg", "*.mp3")
        self.files = sorted(f for e in exts for f in glob.glob(os.path.join(root, "**", e), recursive=True))
        if not self.files:
            raise FileNotFoundError(f"no audio files under {root}")
        self.sample_rate = sample_rate
        self._cache: dict[int, np.ndarray] = {}
        self._cache_max = cache_max

    def __len__(self):
        return len(self.files)

    def _load(self, idx: int) -> np.ndarray:
        if idx in self._cache:
            return self._cache[idx]
        x, fs = sf.read(self.files[idx], dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if fs != self.sample_rate:
            x = soxr.resample(x, fs, self.sample_rate)
        x = x.astype(np.float32)
        if len(self._cache) < self._cache_max:
            self._cache[idx] = x
        return x

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, str]:
        """Random noise segment of length n (tiled if the clip is shorter)."""
        idx = int(rng.integers(len(self.files)))
        x = self._load(idx)
        if len(x) < n:
            x = np.tile(x, n // len(x) + 2)
        s = int(rng.integers(0, len(x) - n + 1))
        return x[s:s + n].copy(), os.path.basename(self.files[idx])


def line_noise(n: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    """Telephone line hiss: pink noise + 50 Hz mains hum."""
    w = rng.standard_normal(n + 1).astype(np.float32)
    pink = np.cumsum(w)[:n]
    pink -= pink.mean()
    pink /= np.abs(pink).max() + 1e-9
    t = np.arange(n, dtype=np.float32) / sample_rate
    hum = 0.3 * np.sin(2 * np.pi * 50.0 * t)
    return (pink + hum).astype(np.float32)


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    ps = float(np.mean(speech ** 2)) + 1e-12
    pn = float(np.mean(noise ** 2)) + 1e-12
    scale = np.sqrt(ps / (pn * 10.0 ** (snr_db / 10.0)))
    return speech + scale * noise


def moving_gain_envelope(noise: np.ndarray, rng: np.random.Generator, depth_db: float = 6.0) -> np.ndarray:
    """Time-varying gain — the mono-audible proxy of a noise source moving in the room.

    (Full moving-source RIR simulation has no demonstrated mono-ASR benefit;
    this 5-liner captures what a single channel actually hears.)
    """
    n = len(noise)
    k = int(rng.integers(3, 8))
    knots = rng.uniform(-depth_db, depth_db, k)
    env_db = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, k), knots)
    return noise * 10.0 ** (env_db / 20.0)

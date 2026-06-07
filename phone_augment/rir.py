"""Room impulse responses: precomputed pool (fast path) or on-the-fly ISM.

Per-sample ISM costs 50-300 ms; a precomputed pool makes the RIR stage ~free.
Build once:  python -m phone_augment.rir --out rir_pool.npz --n 5000
"""

import numpy as np
import scipy.signal as sig


def _simulate_pair(rng: np.random.Generator, cfg) -> tuple[np.ndarray, np.ndarray, dict]:
    """One room -> (rir_speech, rir_noise, meta). Speaker fixed near mic, noise anywhere."""
    import pyroomacoustics as pra  # optional dep, imported lazily

    room_dim = rng.uniform(cfg.room_dim_low, cfg.room_dim_high)
    rt60 = float(rng.uniform(*cfg.rt60_range))
    try:
        e_abs, max_order = pra.inverse_sabine(rt60, room_dim)
    except ValueError:
        e_abs, max_order = 0.3, 10
    room = pra.ShoeBox(room_dim, fs=cfg.sample_rate,
                       materials=pra.Material(e_abs), max_order=min(max_order, 12))
    mic = room_dim * rng.uniform([0.2, 0.2, 0.3], [0.8, 0.8, 0.6])
    room.add_microphone(mic)

    if rng.random() < cfg.close_talk_prob:
        d_sp = float(rng.uniform(0.05, 0.5))
    else:
        d_sp = float(rng.uniform(0.3, 2.0))
    ang = float(rng.uniform(0, 2 * np.pi))
    sp = mic + d_sp * np.array([np.cos(ang), np.sin(ang), rng.uniform(-0.1, 0.1)])
    room.add_source(np.clip(sp, 0.1, room_dim - 0.1).tolist())

    nz = room_dim * rng.uniform([0.1, 0.1, 0.1], [0.9, 0.9, 0.9])
    room.add_source(nz.tolist())

    room.compute_rir()
    meta = {"rt60": round(rt60, 2), "mic_dist_m": round(d_sp, 2)}
    return (np.asarray(room.rir[0][0], dtype=np.float32),
            np.asarray(room.rir[0][1], dtype=np.float32), meta)


def convolve_rir(x: np.ndarray, rir: np.ndarray) -> np.ndarray:
    """Energy-preserving convolution (truncated to input length)."""
    y = sig.fftconvolve(x, rir)[: len(x)]
    e_in = np.sqrt(np.mean(x ** 2) + 1e-12)
    e_out = np.sqrt(np.mean(y ** 2) + 1e-12)
    return (y * e_in / e_out).astype(np.float32)


class RIRPool:
    """Speech/noise RIR pairs. Three modes:

    - RIRPool.load("pool.npz")      : precomputed pool (recommended for training)
    - RIRPool.generate(n, cfg)      : build in memory
    - RIRPool(on_the_fly=cfg)       : simulate per call (slow; demos only)
    """

    def __init__(self, pairs: list | None = None, on_the_fly=None):
        self.pairs = pairs or []
        self.cfg = on_the_fly
        if not self.pairs and self.cfg is None:
            raise ValueError("need a pool or on_the_fly config")

    @classmethod
    def generate(cls, n: int, cfg, seed: int = 0, verbose: bool = False) -> "RIRPool":
        rng = np.random.default_rng(seed)
        pairs = []
        for i in range(n):
            pairs.append(_simulate_pair(rng, cfg))
            if verbose and (i + 1) % 100 == 0:
                print(f"rir pool: {i + 1}/{n}")
        return cls(pairs)

    def save(self, path: str):
        flat = {}
        for i, (rs, rn, meta) in enumerate(self.pairs):
            flat[f"s{i}"] = rs
            flat[f"n{i}"] = rn
            flat[f"m{i}"] = np.array([meta["rt60"], meta["mic_dist_m"]], dtype=np.float32)
        np.savez_compressed(path, count=len(self.pairs), **flat)

    @classmethod
    def load(cls, path: str) -> "RIRPool":
        z = np.load(path)
        n = int(z["count"])
        pairs = [(z[f"s{i}"], z[f"n{i}"],
                  {"rt60": float(z[f"m{i}"][0]), "mic_dist_m": float(z[f"m{i}"][1])})
                 for i in range(n)]
        return cls(pairs)

    def sample(self, rng: np.random.Generator):
        if self.pairs:
            return self.pairs[int(rng.integers(len(self.pairs)))]
        return _simulate_pair(rng, self.cfg)


def _main():
    import argparse
    from .config import AugmentConfig

    ap = argparse.ArgumentParser(description="Precompute an RIR pool")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pool = RIRPool.generate(a.n, AugmentConfig(), seed=a.seed, verbose=True)
    pool.save(a.out)
    print(f"saved {a.n} rir pairs -> {a.out}")


if __name__ == "__main__":
    _main()

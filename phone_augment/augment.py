"""Main augmentation chain — composable, seedable, returns full metadata."""

import numpy as np
import scipy.signal as sig
import soxr

from .codecs import apply_codec, resolve_weights
from .config import AugmentConfig
from .noise import NoiseBank, line_noise, mix_at_snr, moving_gain_envelope
from .packet_loss import gilbert_elliot_loss
from .rir import RIRPool, convolve_rir


class PhoneAugment:
    """Apply the full telephone degradation chain to a clean utterance.

    >>> bank = NoiseBank("noises/")
    >>> aug = PhoneAugment(bank, rir_pool=RIRPool.load("rir_pool.npz"))   # P1
    >>> aug = PhoneAugment(bank, config=AugmentConfig.phone())            # P2
    >>> y, meta = aug(x, seed=123)
    """

    def __init__(self, noise_bank: NoiseBank, rir_pool: RIRPool | None = None,
                 config: AugmentConfig | None = None):
        self.cfg = config or AugmentConfig()
        self.noise_bank = noise_bank
        self.rir_pool = rir_pool
        if self.cfg.use_rir and rir_pool is None:
            # fall back to on-the-fly simulation (slow; fine for demos)
            self.rir_pool = RIRPool(on_the_fly=self.cfg)
        self._codec_names, self._codec_probs = resolve_weights(self.cfg.codec_weights)
        self._sos = sig.butter(4, [300, 3400], btype="band", fs=8000, output="sos")

    # ------------------------------------------------------------------ #
    def __call__(self, x16: np.ndarray, seed: int | None = None,
                 rng: np.random.Generator | None = None):
        """x16: mono float32 at cfg.sample_rate. Returns (audio, meta)."""
        cfg = self.cfg
        if rng is None:
            rng = np.random.default_rng(seed)
        meta: dict = {}

        # --- A: room ---------------------------------------------------
        rir_n = None
        if cfg.use_rir and rng.random() < cfg.p_rir:
            rir_s, rir_n, rmeta = self.rir_pool.sample(rng)
            x = convolve_rir(x16, rir_s)
            meta["rir"] = rmeta
        else:
            x = x16.astype(np.float32, copy=True)
            meta["rir"] = None

        # --- B: additive noise ------------------------------------------
        noises = []
        if rng.random() < cfg.p_bg_noise:
            nz, src = self.noise_bank.sample(len(x), rng)
            if rir_n is not None:
                nz = convolve_rir(nz, rir_n)
            snr = float(rng.uniform(*cfg.bg_snr_db))
            x = mix_at_snr(x, nz, snr)
            noises.append({"type": "bg", "src": src, "snr_db": round(snr, 1)})
        if rng.random() < cfg.p_fg_noise:
            nz, src = self.noise_bank.sample(len(x), rng)
            moved = rng.random() < cfg.p_moving_env
            if moved:
                nz = moving_gain_envelope(nz, rng, cfg.moving_env_db)
            if rir_n is not None:
                nz = convolve_rir(nz, rir_n)
            snr = float(rng.uniform(*cfg.fg_snr_db))
            x = mix_at_snr(x, nz, snr)
            noises.append({"type": "fg", "src": src, "snr_db": round(snr, 1), "moving_env": moved})
        if rng.random() < cfg.p_line_noise:
            nz = line_noise(len(x), cfg.sample_rate, rng)
            snr = float(rng.uniform(*cfg.line_snr_db))
            x = mix_at_snr(x, nz, snr)
            noises.append({"type": "line", "snr_db": round(snr, 1)})
        meta["noises"] = noises

        # --- C: telephone band -------------------------------------------
        x8 = soxr.resample(x, cfg.sample_rate, 8000)
        bp = rng.random() < cfg.p_bandpass
        if bp:
            x8 = sig.sosfilt(self._sos, x8)
        x8 = x8.astype(np.float32)
        meta["bandpass_300_3400"] = bp

        # --- D: codec ------------------------------------------------------
        codec = str(rng.choice(self._codec_names, p=self._codec_probs))
        x8 = apply_codec(x8, codec)
        meta["codec"] = codec

        # --- E: packet loss --------------------------------------------------
        if rng.random() < cfg.p_packet_loss:
            loss_rate = float(rng.uniform(*cfg.loss_rate_range))
            mean_burst = float(rng.uniform(*cfg.mean_burst_frames))
            plc = rng.random() < cfg.p_plc
            x8, lost = gilbert_elliot_loss(x8, rng, loss_rate, mean_burst,
                                           cfg.frame_ms, plc=plc)
            meta["packet_loss"] = {"rate": round(loss_rate, 3),
                                   "frames_lost": lost, "plc": plc}
        else:
            meta["packet_loss"] = None

        # --- F: level -----------------------------------------------------------
        x8 = x8 * 10.0 ** (rng.uniform(*cfg.gain_db_range) / 20.0)
        if rng.random() < cfg.p_clip:
            x8 = np.clip(x8 * rng.uniform(1.5, 3.0), -1.0, 1.0)
            meta["clipped"] = True
        peak = np.abs(x8).max()
        if peak > 0.99:
            x8 = x8 * 0.99 / peak
        x8 = x8.astype(np.float32)

        # --- output rate -------------------------------------------------------
        if cfg.out_sample_rate != 8000:
            x8 = soxr.resample(x8, 8000, cfg.out_sample_rate).astype(np.float32)
        meta["sample_rate"] = cfg.out_sample_rate
        return x8, meta

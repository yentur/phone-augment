"""On-the-fly augmentation inside a PyTorch DataLoader (recommended for training).

Fresh noise/SNR/codec every epoch (per-epoch mixing beats static offline copies).
Keep ~15-20% of samples clean to avoid clean-condition regression.
"""

import numpy as np
import soundfile as sf
import soxr
import torch
from torch.utils.data import DataLoader, Dataset

from phone_augment import AugmentConfig, NoiseBank, PhoneAugment, RIRPool


class AugmentedSTTDataset(Dataset):
    def __init__(self, items, noise_dir, rir_pool_path=None,
                 clean_prob=0.2, out_sr=16000):
        """items: list of (audio_path, transcript)."""
        self.items = items
        self.clean_prob = clean_prob
        cfg = AugmentConfig(out_sample_rate=out_sr)
        pool = RIRPool.load(rir_pool_path) if rir_pool_path else None
        if pool is None:
            cfg = AugmentConfig.phone(out_sample_rate=out_sr)  # P2 fallback
        self.aug = PhoneAugment(NoiseBank(noise_dir), rir_pool=pool, config=cfg)
        self.out_sr = out_sr

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, text = self.items[idx]
        x, fs = sf.read(path, dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if fs != self.aug.cfg.sample_rate:
            x = soxr.resample(x, fs, self.aug.cfg.sample_rate)

        if np.random.random() < self.clean_prob:
            # clean copy at output rate (prevents clean-set regression)
            y = soxr.resample(x, self.aug.cfg.sample_rate, self.out_sr)
        else:
            y, _ = self.aug(x)  # unseeded -> new mix every epoch (PEM)
        return torch.from_numpy(y.copy()), text


if __name__ == "__main__":
    items = [("path/to/clip.wav", "merhaba size nasil yardimci olabilirim")]
    ds = AugmentedSTTDataset(items, noise_dir="noises/", rir_pool_path="rir_pool.npz")
    dl = DataLoader(ds, batch_size=8, num_workers=8,
                    collate_fn=lambda b: b)  # plug your own collator

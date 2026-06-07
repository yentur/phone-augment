"""Batch CLI: augment a directory of audio files with multiprocessing.

    phone-augment IN_DIR OUT_DIR --variants 4 --pipeline p1 --workers 8 \
        --noise-dir noises/ [--rir-pool rir_pool.npz] [--out-sr 16000]
"""

import argparse
import glob
import json
import os
from functools import partial
from multiprocessing import Pool

import numpy as np
import soundfile as sf
import soxr

_worker_aug = None  # per-process singleton


def _init_worker(noise_dir, rir_pool_path, pipeline, out_sr):
    global _worker_aug
    from .augment import PhoneAugment
    from .config import AugmentConfig
    from .noise import NoiseBank
    from .rir import RIRPool

    bank = NoiseBank(noise_dir)
    if pipeline == "p2":
        cfg = AugmentConfig.phone(out_sample_rate=out_sr)
        pool = None
    else:
        cfg = AugmentConfig(out_sample_rate=out_sr)
        pool = RIRPool.load(rir_pool_path) if rir_pool_path else None
    _worker_aug = PhoneAugment(bank, rir_pool=pool, config=cfg)


def _process(path, out_dir, variants, seed_base):
    x, fs = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if fs != _worker_aug.cfg.sample_rate:
        x = soxr.resample(x, fs, _worker_aug.cfg.sample_rate)
    base = os.path.splitext(os.path.basename(path))[0]
    metas = []
    for v in range(1, variants + 1):
        seed = abs(hash(f"{seed_base}:{base}:{v}")) % (2 ** 32)
        y, meta = _worker_aug(x, seed=seed)
        out = os.path.join(out_dir, f"{base}__v{v}.wav")
        sf.write(out, y, meta["sample_rate"])
        meta["file"] = os.path.basename(out)
        metas.append(meta)
    return base, metas


def main():
    ap = argparse.ArgumentParser(prog="phone-augment",
                                 description="Telephone-channel augmentation for STT training data")
    ap.add_argument("in_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--noise-dir", required=True, help="directory of noise wav files (MUSAN, ESC-50, own recordings)")
    ap.add_argument("--rir-pool", default=None, help="precomputed RIR pool .npz (build: python -m phone_augment.rir)")
    ap.add_argument("--pipeline", choices=["p1", "p2"], default="p1",
                    help="p1=RIR+noise+codec+loss, p2=no RIR (faster, pure telephony)")
    ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--out-sr", type=int, default=8000, help="output sample rate (use 16000 for 16k models)")
    ap.add_argument("--seed", default="0")
    a = ap.parse_args()

    if a.pipeline == "p1" and not a.rir_pool:
        print("note: p1 without --rir-pool simulates rooms on the fly (slow). "
              "Build a pool first: python -m phone_augment.rir --out rir_pool.npz --n 5000")

    os.makedirs(a.out_dir, exist_ok=True)
    exts = ("*.wav", "*.flac", "*.mp3", "*.ogg")
    files = sorted(f for e in exts for f in glob.glob(os.path.join(a.in_dir, e)))
    if not files:
        raise SystemExit(f"no audio files in {a.in_dir}")

    manifest = {}
    with Pool(a.workers, initializer=_init_worker,
              initargs=(a.noise_dir, a.rir_pool, a.pipeline, a.out_sr)) as pool:
        fn = partial(_process, out_dir=a.out_dir, variants=a.variants, seed_base=a.seed)
        for i, (base, metas) in enumerate(pool.imap_unordered(fn, files), 1):
            manifest[base] = metas
            print(f"[{i}/{len(files)}] {base}", flush=True)

    with open(os.path.join(a.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"done: {len(files)} files x {a.variants} variants -> {a.out_dir}")


if __name__ == "__main__":
    main()

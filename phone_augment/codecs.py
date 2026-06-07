"""Telephone codec simulation via ffmpeg (encode -> decode round trip, piped).

Codecs grouped by distortion severity (Vu et al., APSIPA 2019): the
"highly distorted" group (GSM-FR, low-rate AMR-NB/Opus) matches real
telephony best and should carry most of the weight.
"""

import io
import shutil
import subprocess

import numpy as np
import soundfile as sf

# name -> (encode_args, container)
CODECS = {
    "gsm-fr":       (["-c:a", "libgsm", "-ar", "8000"], "gsm"),
    "amr-nb-4.75k": (["-c:a", "libopencore_amrnb", "-b:a", "4.75k", "-ar", "8000"], "amr"),
    "amr-nb-7.4k":  (["-c:a", "libopencore_amrnb", "-b:a", "7.4k", "-ar", "8000"], "amr"),
    "opus-5.5k":    (["-c:a", "libopus", "-b:a", "5.5k", "-ar", "8000", "-application", "voip"], "ogg"),
    "opus-10k":     (["-c:a", "libopus", "-b:a", "10k", "-ar", "8000", "-application", "voip"], "ogg"),
    "g711-mulaw":   (["-c:a", "pcm_mulaw", "-ar", "8000"], "wav"),
    "g711-alaw":    (["-c:a", "pcm_alaw", "-ar", "8000"], "wav"),
    "g726-16k":     (["-c:a", "adpcm_g726", "-b:a", "16k", "-ar", "8000"], "wav"),
    "g726-32k":     (["-c:a", "adpcm_g726", "-b:a", "32k", "-ar", "8000"], "wav"),
    "mp3-8k":       (["-c:a", "libmp3lame", "-b:a", "8k", "-ar", "8000"], "mp3"),
}

_available: dict[str, bool] = {}


def _ffmpeg_encoders() -> str:
    if "_list" not in _available:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg not found on PATH")
        out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                             capture_output=True, text=True)
        _available["_list"] = out.stdout
    return _available["_list"]


def codec_available(name: str) -> bool:
    if name == "none":
        return True
    if name not in _available:
        enc = CODECS[name][0][1]  # encoder name after -c:a
        _available[name] = enc in _ffmpeg_encoders()
    return _available[name]


def resolve_weights(weights: dict) -> tuple[list, np.ndarray]:
    """Drop codecs whose encoder is missing, renormalize."""
    names = [n for n, w in weights.items() if w > 0 and (n == "none" or n in CODECS) and codec_available(n)]
    w = np.array([weights[n] for n in names], dtype=np.float64)
    if not names:
        return ["none"], np.array([1.0])
    return names, w / w.sum()


def apply_codec(x8: np.ndarray, name: str) -> np.ndarray:
    """Round-trip 8 kHz mono float32 audio through a codec. Returns same length."""
    if name == "none":
        return x8
    args, container = CODECS[name]
    buf = io.BytesIO()
    sf.write(buf, x8, 8000, format="WAV", subtype="PCM_16")
    enc = subprocess.run(
        ["ffmpeg", "-loglevel", "quiet", "-f", "wav", "-i", "pipe:0", *args, "-f", container, "pipe:1"],
        input=buf.getvalue(), capture_output=True)
    dec = subprocess.run(
        ["ffmpeg", "-loglevel", "quiet", "-f", container, "-i", "pipe:0",
         "-ar", "8000", "-ac", "1", "-f", "wav", "pipe:1"],
        input=enc.stdout, capture_output=True)
    if not dec.stdout:
        return x8  # codec failed; degrade gracefully
    y, _ = sf.read(io.BytesIO(dec.stdout), dtype="float32")
    if len(y) >= len(x8):
        return y[: len(x8)].astype(np.float32)
    out = np.zeros_like(x8)
    out[: len(y)] = y
    return out

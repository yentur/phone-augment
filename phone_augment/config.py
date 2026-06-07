"""Evidence-based default configuration.

Defaults follow the literature:
- SNR ranges: foreground U(0,30) dB / background U(10,40) dB (He et al. 2018 conventions)
- Highly-distorted codecs weighted up (Vu et al., APSIPA 2019: -7.3..-12.8 abs WER)
- Burst packet loss 5-20% via Gilbert-Elliot (Fernandez-Gallego & Toledano 2021/2022)
- RIR applied with p=0.6; phone calls are mostly close-talk (Ko et al. 2017 for far-field)
"""

from dataclasses import dataclass, field


@dataclass
class AugmentConfig:
    # io
    sample_rate: int = 16000          # working rate for room/noise stages
    out_sample_rate: int = 8000       # telephone band output (set 16000 to upsample back)

    # stage A: room impulse response
    use_rir: bool = True              # False => Pipeline 2 ("phone")
    p_rir: float = 0.6
    rt60_range: tuple = (0.15, 0.8)
    room_dim_low: tuple = (2.5, 2.5, 2.4)
    room_dim_high: tuple = (10.0, 8.0, 3.5)
    close_talk_prob: float = 0.8      # speaker 5-50 cm from mic, else 0.3-2 m

    # stage B: additive noise
    p_bg_noise: float = 0.85
    bg_snr_db: tuple = (10.0, 40.0)
    p_fg_noise: float = 0.45
    fg_snr_db: tuple = (0.0, 30.0)
    p_line_noise: float = 0.4
    line_snr_db: tuple = (15.0, 35.0)
    p_moving_env: float = 0.5         # time-varying gain on fg noise ("moving source" mono proxy)
    moving_env_db: float = 6.0

    # stage C: telephone band
    p_bandpass: float = 0.7           # 300-3400 Hz PSTN mask

    # stage D: codec  (name -> weight; names must exist in codecs.CODECS)
    codec_weights: dict = field(default_factory=lambda: {
        "gsm-fr": 0.20,
        "amr-nb-4.75k": 0.15,         # auto-skipped if ffmpeg lacks the encoder
        "amr-nb-7.4k": 0.10,
        "opus-5.5k": 0.15,
        "opus-10k": 0.10,
        "g711-mulaw": 0.10,
        "g726-16k": 0.10,
        "none": 0.10,
    })

    # stage E: packet loss
    p_packet_loss: float = 0.3
    loss_rate_range: tuple = (0.05, 0.20)
    mean_burst_frames: tuple = (1.5, 3.0)
    frame_ms: int = 20
    p_plc: float = 0.5                # simple repeat-decay concealment instead of zerofill

    # stage F: level
    gain_db_range: tuple = (-10.0, 6.0)
    p_clip: float = 0.05              # occasional mild clipping (bad mics)

    @classmethod
    def phone(cls, **kw) -> "AugmentConfig":
        """Pipeline 2 preset: no room simulation, pure telephony chain."""
        return cls(use_rir=False, **kw)

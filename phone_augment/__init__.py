"""phone-augment: realistic telephone-channel data augmentation for noise-robust STT.

Pipeline (physical signal order):
    speech -> [room/RIR] -> [additive noise @ random SNR] -> [8 kHz + bandpass]
           -> [codec simulation] -> [burst packet loss] -> [level perturbation]

Two presets:
    P1 ("full")  : RIR + noise + codec + packet loss  (far-field + telephony)
    P2 ("phone") : noise + codec + packet loss        (pure telephony, faster)
"""

from .config import AugmentConfig
from .augment import PhoneAugment
from .noise import NoiseBank
from .rir import RIRPool

__version__ = "0.1.0"
__all__ = ["PhoneAugment", "AugmentConfig", "NoiseBank", "RIRPool"]

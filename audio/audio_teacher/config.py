from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


MATERIAL_CLASSES = ("ceramic", "glass", "metal", "plastic")


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 22_050
    duration_seconds: float = 1.0
    n_fft: int = 1_024
    hop_length: int = 512
    n_mels: int = 128
    f_min: float = 0.0
    f_max: float | None = None
    preprocessing: str = "project"
    normalization: str = "none"
    peak_target: float = 0.5
    crop_mode: str = "random_early"

    def __post_init__(self):
        if self.preprocessing != "project":
            raise ValueError("Only project preprocessing is supported")
        if self.normalization not in ("none", "peak"):
            raise ValueError("normalization must be none or peak")
        if not 0 < self.peak_target <= 1:
            raise ValueError("peak_target must be in (0, 1]")
        if self.crop_mode not in ("random_early", "onset"):
            raise ValueError("crop_mode must be random_early or onset")

    @property
    def num_samples(self) -> int:
        return round(self.sample_rate * self.duration_seconds)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "AudioConfig":
        return cls(**values)


@dataclass(frozen=True)
class ModelConfig:
    base_channels: int = 16
    dropout: float = 0.1
    architecture: str = "matcha"

    def __post_init__(self):
        if self.architecture != "matcha":
            raise ValueError("Only the Matcha CNN architecture is supported")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ModelConfig":
        return cls(**values)


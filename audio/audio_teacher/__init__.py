"""Standalone impact-sound material teacher."""

from .config import AudioConfig, ModelConfig
from .inference import AudioTeacher, Prediction
from .model import ImpactCNN

__all__ = [
    "AudioConfig",
    "AudioTeacher",
    "ImpactCNN",
    "ModelConfig",
    "Prediction",
]


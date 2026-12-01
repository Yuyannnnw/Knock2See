from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from .audio import WaveformInput, prepare_waveform
from .config import AudioConfig, MATERIAL_CLASSES, ModelConfig
from .spectral_match import SpectralTeacher


@dataclass(frozen=True)
class Prediction:
    label: str
    probabilities: Mapping[str, float]
    confidence: float
    entropy: float
    normalized_entropy: float
    margin: float


class AudioTeacher:
    """Frozen inference wrapper for impact-material predictions."""

    def __init__(
        self,
        model: torch.nn.Module,
        classes: Sequence[str] = MATERIAL_CLASSES,
        *,
        temperature: float = 1.0,
        device: str | torch.device | None = None,
    ) -> None:
        self.classes = tuple(classes)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval()
        self.temperature = float(temperature)
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @property
    def audio_config(self) -> AudioConfig:
        return self.model.audio_config

    @classmethod
    def from_checkpoint(
        cls, checkpoint_path: str | Path, *, device: str | torch.device | None = None
    ) -> "AudioTeacher":
        map_location = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
        classes = tuple(checkpoint["classes"])
        audio_config = AudioConfig.from_dict(checkpoint["audio_config"])
        model_config = ModelConfig.from_dict(checkpoint["model_config"])
        if checkpoint.get("classifier") != "spectral_match" or classes != MATERIAL_CLASSES:
            raise ValueError("Expected a four-material spectral-match checkpoint")
        model = SpectralTeacher(len(classes), audio_config, model_config, checkpoint["template_shape"],
                                checkpoint["settings"], checkpoint["cnn_temperature"],
                                checkpoint["durations"], checkpoint["alpha"])
        model.load_state_dict(checkpoint["model_state"])
        return cls(
            model,
            classes,
            temperature=checkpoint.get("temperature", 1.0),
            device=map_location,
        )

    def predict_proba(
        self, waveform: WaveformInput, sample_rate: int | None = None
    ) -> np.ndarray:
        """Return class probabilities in ``self.classes`` order."""
        samples = prepare_waveform(waveform, self.audio_config, sample_rate=sample_rate)
        with torch.inference_mode():
            logits = self.model(samples.unsqueeze(0).to(self.device)) / self.temperature
            probabilities = logits.softmax(dim=-1)[0]
        return probabilities.cpu().numpy()

    def predict(
        self, waveform: WaveformInput, sample_rate: int | None = None
    ) -> Prediction:
        probabilities = self.predict_proba(waveform, sample_rate=sample_rate)
        index = int(probabilities.argmax())
        safe = np.clip(probabilities, 1e-12, 1.0)
        entropy = float(-(safe * np.log(safe)).sum())
        sorted_probabilities = np.sort(probabilities)
        margin = float(sorted_probabilities[-1] - sorted_probabilities[-2])
        return Prediction(
            label=self.classes[index],
            probabilities={name: float(probabilities[i]) for i, name in enumerate(self.classes)},
            confidence=float(probabilities[index]),
            entropy=entropy,
            normalized_entropy=entropy / float(np.log(len(self.classes))),
            margin=margin,
        )


from __future__ import annotations

import torch
from torch import nn
import torchaudio

from .config import AudioConfig, ModelConfig


class MatchaConv(nn.Module):
    def __init__(self, inputs: int, outputs: int, pooling: tuple[int, int], dropout: float):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, 3, padding=1)
        self.bn = nn.BatchNorm2d(outputs)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(pooling)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.maxpool(self.relu(self.bn(self.conv(x)))))


class ImpactCNN(nn.Module):
    """Matcha's released four-block mel CNN."""

    def __init__(self, num_classes: int, audio_config: AudioConfig | None = None,
                 model_config: ModelConfig | None = None) -> None:
        super().__init__()
        self.audio_config = audio_config or AudioConfig()
        self.model_config = model_config or ModelConfig()
        audio, model = self.audio_config, self.model_config
        frames = audio.num_samples // audio.hop_length + 1
        if audio.n_mels // 81 != 1 or frames // 36 != 1:
            raise ValueError("Matcha CNN requires mel dimensions that pool to 1x1; use default 1-second/128-mel settings")
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=audio.sample_rate, n_fft=audio.n_fft, hop_length=audio.hop_length,
            f_min=audio.f_min, f_max=audio.f_max or audio.sample_rate / 2,
            n_mels=audio.n_mels, power=2.0,
        )
        channels = model.base_channels
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()
        self.input_bn = nn.BatchNorm2d(1)
        self.layer1 = MatchaConv(1, channels, (3, 2), model.dropout)
        self.layer2 = MatchaConv(channels, channels * 2, (3, 2), model.dropout)
        self.layer3 = MatchaConv(channels * 2, channels * 2, (3, 3), model.dropout)
        self.layer4 = MatchaConv(channels * 2, channels * 2, (3, 3), model.dropout)
        self.dense1 = nn.Linear(channels * 2, channels * 2)
        self.dense_bn = nn.BatchNorm1d(channels * 2)
        self.dense2 = nn.Linear(channels * 2, num_classes)
        self.dropout = nn.Dropout(0.5)
        self.relu = nn.ReLU()

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim != 2:
            raise ValueError(f"Expected [batch, samples], got {tuple(waveform.shape)}")
        return self.from_mel(self.amplitude_to_db(self.mel(waveform)))

    def from_mel(self, mel):
        out = self.input_bn(mel.unsqueeze(1))
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            out = layer(out)
        out = out.reshape(len(out), -1)
        return self.dense2(self.dropout(self.relu(self.dense_bn(self.dense1(out)))))

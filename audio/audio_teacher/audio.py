from __future__ import annotations

import random
from pathlib import Path
from typing import Union

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio.functional as AF

from .config import AudioConfig

WaveformInput = Union[str, Path, np.ndarray, torch.Tensor]


def prepare_waveform(source: WaveformInput, config: AudioConfig, *,
                     sample_rate: int | None = None, training: bool = False) -> torch.Tensor:
    """Select channel 0, resample, crop, and right-pad; deterministic at inference."""
    if isinstance(source, (str, Path)):
        samples, file_rate = sf.read(str(source), always_2d=True, dtype="float32")
        if sample_rate is not None and sample_rate != file_rate:
            raise ValueError(f"Provided sample_rate={sample_rate} disagrees with file rate {file_rate}")
        sample_rate = file_rate
        waveform = torch.from_numpy(samples[:, 0].copy())
    else:
        if sample_rate is None:
            raise ValueError("sample_rate is required when waveform samples are passed directly")
        waveform = torch.as_tensor(source, dtype=torch.float32).detach().cpu()
        if waveform.ndim == 2:
            waveform = waveform[0] if waveform.shape[0] <= 8 else waveform[:, 0]
        if waveform.ndim != 1:
            raise ValueError("Expected a 1-D waveform or a 2-D waveform with channels on either axis")
        waveform = waveform.contiguous()
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if waveform.numel() == 0 or not torch.isfinite(waveform).all():
        raise ValueError("Waveform must be nonempty and finite")
    if sample_rate != config.sample_rate:
        waveform = AF.resample(waveform, sample_rate, config.sample_rate)
    start = random.randint(0, waveform.numel() // 10) if training and config.crop_mode == "random_early" else 0
    waveform = waveform[start:start + config.num_samples]
    waveform = F.pad(waveform, (0, config.num_samples - waveform.numel()))
    if config.normalization == "peak":
        waveform = waveform * (config.peak_target / waveform.abs().max().clamp_min(1e-8))
    return waveform


class LinearGain(torch.nn.Module):
    """Apply random gain between -20 and -1 dB without clipping."""
    def forward(self, waveform):
        gain_db = random.uniform(-20.0, -1.0)
        return waveform * (10.0 ** (gain_db / 20.0))


class LightAugmentation(torch.nn.Module):
    """Onset-preserving polarity, linear gain, and moderate relative noise."""
    def forward(self, waveform):
        if random.random() < 0.5:
            waveform = -waveform
        if random.random() < 0.5:
            waveform = LinearGain()(waveform)
        if random.random() < 0.3:
            rms = waveform.square().mean().sqrt()
            noise_rms = rms / (10 ** (random.uniform(20., 35.) / 20.))
            waveform = waveform + torch.randn_like(waveform) * noise_rms
        return waveform

"""Combine spectral-template similarity with calibrated CNN logits."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
from .model import ImpactCNN

def waveform_spectrum(samples, rate, durations=(.02, .1, 1.)):
    freqs = np.geomspace(100, 10000, 512)
    views = []
    for duration in durations:
        segment = samples[:int(rate * duration)]
        fft = np.abs(np.fft.rfft(segment, n=32768))
        values = np.interp(freqs, np.fft.rfftfreq(32768, 1 / rate), fft)
        views.append(np.log(np.maximum(values / max(values.max(), 1e-12), 1e-6)))
    return np.array(views)


def scores(x, prototypes, labels, window, smooth, shift):
    a = gaussian_filter1d(x[:, window], smooth, axis=-1)
    b = gaussian_filter1d(prototypes[:, window], smooth, axis=-1)
    a = a[:, 32:-32].copy()
    a -= a.mean(1, keepdims=True)
    a /= np.linalg.norm(a, axis=1, keepdims=True).clip(1e-8)
    best = np.full((len(a), len(b)), -1.)
    for offset in range(-shift, shift + 1, 2):
        templates = b[:, 32+offset:480+offset].copy()
        templates -= templates.mean(1, keepdims=True)
        templates /= np.linalg.norm(templates, axis=1, keepdims=True).clip(1e-8)
        best = np.maximum(best, a @ templates.T)
    return np.stack([best[:, labels == c].max(1) for c in range(4)], axis=1)


class SpectralTeacher(ImpactCNN):
    def __init__(self, classes, audio, model, shape, settings, cnn_temperature, durations=(.02, .1, 1.), alpha=1.):
        super().__init__(classes, audio, model)
        self.settings = settings
        self.durations = durations
        self.alpha = alpha
        self.cnn_temperature = cnn_temperature
        self.register_buffer("templates", torch.zeros(shape))
        self.register_buffer("template_labels", torch.zeros(shape[0], dtype=torch.long))

    def forward(self, waveform):
        window, smooth, shift, weight = self.settings
        x = np.stack([waveform_spectrum(w, self.audio_config.sample_rate, self.durations)
                      for w in waveform.detach().cpu().numpy()])
        windows = window if isinstance(window, list) else [window]
        sim = np.mean([scores(x, self.templates.cpu().numpy(), self.template_labels.cpu().numpy(),
                              int(i), smooth, int(shift)) for i in windows], axis=0)
        return self.alpha * waveform.new_tensor(sim) + weight * super().forward(waveform) / self.cnn_temperature

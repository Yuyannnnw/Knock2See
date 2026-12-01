from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import soundfile as sf
from torch.utils.data import Dataset

from .audio import LightAugmentation, prepare_waveform
from .config import AudioConfig, MATERIAL_CLASSES


@dataclass(frozen=True)
class AudioExample:
    path: Path
    label: int


def _candidate_dirs(root: Path, class_name: str, split: str) -> tuple[Path, Path]:
    # Support both <root>/<class>/<split> and <root>/<split>/<class> layouts.
    return root / class_name / split, root / split / class_name


def find_examples(
    root: str | Path,
    split: str,
    classes: Sequence[str] = MATERIAL_CLASSES,
) -> list[AudioExample]:
    root = Path(root)
    examples: list[AudioExample] = []
    missing: list[str] = []
    for label, class_name in enumerate(classes):
        directories = [p for p in _candidate_dirs(root, class_name, split) if p.is_dir()]
        if len(directories) > 1:
            raise ValueError(f"Ambiguous dataset layout for {class_name}/{split}: {directories}")
        if not directories:
            missing.append(class_name)
            continue
        paths = sorted(
            p for p in directories[0].rglob("*") if p.is_file() and p.suffix.lower() == ".wav"
        )
        if not paths:
            missing.append(class_name)
        examples.extend(AudioExample(path=p, label=label) for p in paths)
    if missing:
        raise FileNotFoundError(
            f"No WAV files for split '{split}' and classes {missing} under {root}"
        )
    return examples


class ImpactAudioDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        examples: Sequence[AudioExample],
        audio_config: AudioConfig,
        *,
        training: bool = False,
        augment: bool = False,
        cache_audio: bool = False,
        augmentation_mode: str = "light",
    ) -> None:
        self.examples = list(examples)
        self.audio_config = audio_config
        self.training = training
        self.augment = augment
        if augmentation_mode not in ("light", "none"):
            raise ValueError("augmentation_mode must be light or none")
        self.augmentation = LightAugmentation() if augment and augmentation_mode == "light" else None
        self.audio_cache = None
        if cache_audio:
            self.audio_cache = []
            for example in self.examples:
                samples, rate = sf.read(example.path, dtype="float32", always_2d=True)
                self.audio_cache.append((torch.from_numpy(samples[:, 0].copy()), rate))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        example = self.examples[index]
        source, rate = (example.path, None) if self.audio_cache is None else self.audio_cache[index]
        waveform = prepare_waveform(
            source,
            self.audio_config,
            sample_rate=rate,
            training=self.training,
        )
        if self.augmentation is not None:
            waveform = self.augmentation(waveform.unsqueeze(0)).squeeze(0)
        return waveform, example.label

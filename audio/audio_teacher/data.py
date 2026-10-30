from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import soundfile as sf
from torch.utils.data import Dataset

from .audio import LightAugmentation, build_matcha_augmentation, prepare_waveform
from .config import AudioConfig, MATERIAL_CLASSES


@dataclass(frozen=True)
class AudioExample:
    path: Path
    label: int


def _candidate_dirs(root: Path, class_name: str, split: str) -> tuple[Path, Path]:
    # Matcha uses <root>/<class>/<split>; <root>/<split>/<class> is also common.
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


def stratified_train_val_split(
    examples: Sequence[AudioExample], val_fraction: float, seed: int
) -> tuple[list[AudioExample], list[AudioExample]]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    generator = torch.Generator().manual_seed(seed)
    train: list[AudioExample] = []
    valid: list[AudioExample] = []
    labels = sorted({example.label for example in examples})
    for label in labels:
        group = [example for example in examples if example.label == label]
        if len(group) < 2:
            raise ValueError(f"Class index {label} needs at least 2 training examples")
        order = torch.randperm(len(group), generator=generator).tolist()
        count = max(1, min(len(group) - 1, round(len(group) * val_fraction)))
        valid.extend(group[index] for index in order[:count])
        train.extend(group[index] for index in order[count:])
    return train, valid


class ImpactAudioDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        examples: Sequence[AudioExample],
        audio_config: AudioConfig,
        *,
        training: bool = False,
        augment: bool = False,
        cache_audio: bool = False,
        augmentation_mode: str = "full",
    ) -> None:
        self.examples = list(examples)
        self.audio_config = audio_config
        self.training = training
        self.augment = augment
        if augmentation_mode not in ("full", "light", "none"):
            raise ValueError("augmentation_mode must be full, light, or none")
        self.augmentation = (LightAugmentation() if augmentation_mode == "light"
                             else build_matcha_augmentation(audio_config)) if augment and augmentation_mode != "none" else None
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


def optional_examples(root: str | Path, split: str, classes: Sequence[str]):
    """Only an entirely absent split is optional; malformed splits fail."""
    root = Path(root)
    exists = (root / split).exists() or any((root / c / split).exists() for c in classes)
    return find_examples(root, split, classes) if exists else []


def object_validation_fold(training, validation, fold):
    """Rotate a training object into validation; never include the test partition."""
    if fold == 0:
        return list(training), list(validation)
    output_train, output_valid = [], []
    def identity(example):
        if "_row_" not in example.path.stem:
            raise ValueError("Object-fold validation requires RealImpact <object_id>_row_<index> filenames")
        return example.path.stem.split("_row_")[0]
    for label in sorted({example.label for example in training}):
        train_group = [e for e in training if e.label == label]
        valid_group = [e for e in validation if e.label == label]
        train_ids = sorted({identity(e) for e in train_group})
        valid_ids = {identity(e) for e in valid_group}
        if set(train_ids) & valid_ids:
            raise ValueError("Object identity overlaps training and validation")
        if fold > len(train_ids):
            raise ValueError(f"Not enough training objects for validation fold {fold}")
        heldout = train_ids[fold - 1]
        for example in train_group + valid_group:
            (output_valid if identity(example) == heldout else output_train).append(example)
    return output_train, output_valid


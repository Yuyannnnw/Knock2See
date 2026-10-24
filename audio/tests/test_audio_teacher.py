from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from audio_teacher import AudioConfig, AudioTeacher, ImpactCNN, ModelConfig
from audio_teacher.audio import prepare_waveform
from audio_teacher.config import MATERIAL_CLASSES
from audio_teacher.data import find_examples, stratified_train_val_split


def test_prepare_waveform_resamples_stereo_and_pads(tmp_path: Path) -> None:
    source_rate = 8_000
    t = np.arange(source_rate // 2, dtype=np.float32) / source_rate
    stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 220 * t)], axis=1)
    path = tmp_path / "sample.wav"
    sf.write(path, stereo, source_rate)
    config = AudioConfig(sample_rate=22_050, duration_seconds=1.0)

    waveform = prepare_waveform(path, config)

    assert waveform.shape == (22_050,)
    assert waveform.dtype == torch.float32
    assert torch.isfinite(waveform).all()


def test_dataset_layout_and_stratified_split(tmp_path: Path) -> None:
    samples = np.zeros(100, dtype=np.float32)
    for class_name in MATERIAL_CLASSES:
        directory = tmp_path / class_name / "train"
        directory.mkdir(parents=True)
        for index in range(3):
            sf.write(directory / f"{index}.wav", samples, 22_050)

    examples = find_examples(tmp_path, "train")
    train, valid = stratified_train_val_split(examples, 0.25, seed=5)

    assert len(examples) == 12
    assert len(train) == 8
    assert len(valid) == 4
    assert {example.label for example in valid} == {0, 1, 2, 3}


def test_model_and_prediction_contract() -> None:
    audio = AudioConfig()
    model = ImpactCNN(4, audio, ModelConfig(base_channels=4))
    teacher = AudioTeacher(model, device="cpu")
    waveform = np.zeros(audio.num_samples, dtype=np.float32)

    probabilities = teacher.predict_proba(waveform, sample_rate=audio.sample_rate)
    prediction = teacher.predict(waveform, sample_rate=audio.sample_rate)

    assert probabilities.shape == (4,)
    assert np.isclose(probabilities.sum(), 1.0)
    assert list(prediction.probabilities) == list(MATERIAL_CLASSES)
    assert 0.0 <= prediction.normalized_entropy <= 1.0
    assert 0.0 <= prediction.margin <= 1.0


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    audio = AudioConfig()
    config = ModelConfig(base_channels=4)
    model = ImpactCNN(4, audio, config)
    path = tmp_path / "teacher.pt"
    torch.save(
        {
            "classes": list(MATERIAL_CLASSES),
            "audio_config": audio.to_dict(),
            "model_config": config.to_dict(),
            "model_state": model.state_dict(),
            "temperature": 1.3,
        },
        path,
    )

    teacher = AudioTeacher.from_checkpoint(path, device="cpu")

    assert teacher.classes == MATERIAL_CLASSES
    assert teacher.temperature == 1.3
    assert teacher.audio_config == audio


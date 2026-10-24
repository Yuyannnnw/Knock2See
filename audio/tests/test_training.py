import numpy as np
import soundfile as sf

from audio_teacher import AudioTeacher
from audio_teacher.train import build_parser, train


def test_training_checkpoint_evaluation_and_singleton_batch(tmp_path):
    root = tmp_path / "data"
    for i, material in enumerate(("ceramic", "glass", "metal", "plastic")):
        for split, count in (("train", 3), ("test", 1)):
            directory = root / material / split
            directory.mkdir(parents=True)
            for index in range(count):
                t = np.arange(8000) / 8000
                sf.write(directory / f"{index}.wav", np.sin(2 * np.pi * (200 + i * 150) * t), 8000)
    args = build_parser().parse_args([
        "--data-root", str(root), "--output", str(tmp_path / "model.pt"),
        "--epochs", "1", "--batch-size", "7",
        "--no-augment", "--device", "cpu",
    ])
    # Eight training files produce a singleton remainder with batch_size=7.
    result = train(args)
    assert result["num_train"] == 8
    assert result["num_selection"] == 4
    assert result["test"]["count"] == 4
    assert not result["test_used_for_selection"]
    assert sum(map(sum, result["test"]["confusion_matrix"])) == 4
    teacher = AudioTeacher.from_checkpoint(args.output, device="cpu")
    assert teacher.audio_config.preprocessing == "project"
    assert np.isclose(teacher.predict_proba(root / "glass" / "test" / "0.wav").sum(), 1)

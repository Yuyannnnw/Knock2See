import numpy as np
import pytest
import torch

from audio_teacher import AudioConfig, AudioTeacher, ImpactCNN
from audio_teacher.audio import prepare_waveform
from audio_teacher.data import optional_examples
from audio_teacher.train import MergedBatchSampler, build_parser


def test_matcha_shapes_and_dense_batchnorm():
    model = ImpactCNN(4).eval()
    sizes = []
    hooks = [layer.register_forward_hook(lambda m, i, o: sizes.append(tuple(o.shape)))
             for layer in (model.layer1, model.layer2, model.layer3, model.layer4)]
    with torch.inference_mode():
        output = model(torch.randn(2, 22050))
    for hook in hooks:
        hook.remove()
    assert sizes == [(2, 16, 42, 22), (2, 32, 14, 11), (2, 32, 4, 3), (2, 32, 1, 1)]
    assert output.shape == (2, 4)
    assert isinstance(model.dense_bn, torch.nn.BatchNorm1d)
    assert model.layer1.dropout.p == 0.1
    teacher = AudioTeacher(model, device="cpu")
    assert np.isclose(teacher.predict_proba(np.zeros(22050), 22050).sum(), 1)


def test_project_resamples_and_is_deterministic():
    waveform = torch.sin(torch.arange(48000) * 0.1)
    config = AudioConfig(preprocessing="project")
    a = prepare_waveform(waveform, config, sample_rate=48000)
    b = prepare_waveform(waveform, config, sample_rate=48000)
    assert a.shape == (22050,)
    torch.testing.assert_close(a, b)


def test_singleton_merge_keeps_all_examples():
    batches = list(MergedBatchSampler(17, 8, 7))
    assert [len(batch) for batch in batches] == [8, 9]
    assert sorted(i for batch in batches for i in batch) == list(range(17))


def test_partial_optional_split_fails(tmp_path):
    (tmp_path / "ceramic" / "valid").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        optional_examples(tmp_path, "valid", ("ceramic", "glass", "metal", "plastic"))


def test_project_training_defaults():
    args = build_parser().parse_args([])
    assert (args.epochs, args.batch_size, args.learning_rate, args.patience) == (300, 8, 0.001, 0)
    assert str(args.output) == "artifacts/matcha_project.pt"
    assert not args.calibrate

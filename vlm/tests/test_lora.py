"""LoRA student plumbing on a tiny random Qwen3-VL (CPU). Not a model-quality test."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import peft  # noqa: F401
    import torch
    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration
    CONFIG = AutoConfig.from_pretrained("Qwen/Qwen3-VL-2B-Instruct", local_files_only=True)
    PROCESSOR = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-2B-Instruct", local_files_only=True)
except (ImportError, OSError) as exc:  # optional dependencies or cached files missing
    CONFIG = PROCESSOR = None
    SKIP_REASON = f"LoRA test dependencies unavailable: {exc}"
else:
    SKIP_REASON = ""

from knock2see_vlm.learning import Config, run_student
from knock2see_vlm.predictor import MATERIALS


def tiny_model():
    """Two-layer random Qwen3-VL with the real vocabulary, so the real processor works."""
    torch.manual_seed(0)
    config = CONFIG.__class__.from_dict(CONFIG.to_dict())
    t, v = config.text_config, config.vision_config
    t.hidden_size, t.num_hidden_layers, t.intermediate_size, t.head_dim = 64, 2, 128, 16
    t.num_attention_heads, t.num_key_value_heads = 4, 2
    v.hidden_size, v.depth, v.num_heads, v.intermediate_size = 32, 2, 2, 64
    v.out_hidden_size, v.deepstack_visual_indexes = 64, [1]
    return Qwen3VLForConditionalGeneration(config).eval()


def images(n, seed):
    rng = np.random.default_rng(seed)
    return [Image.fromarray(rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)) for _ in range(n)]


class FakeTeacher:
    def __init__(self):
        self.calls = 0

    def knock(self, material, exclude=()):
        self.calls += 1
        probs = np.full(4, 0.05)
        probs[MATERIALS.index(material)] = 0.85
        return probs, f"clip{self.calls}"


@unittest.skipIf(CONFIG is None, SKIP_REASON)
class LoraStudentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.addClassCleanup(torch.set_num_threads, previous)

    def student(self, stream, test, **kwargs):
        from knock2see_vlm.lora import LoraStudent
        options = dict(model=tiny_model(), processor=PROCESSOR, steps_per_update=8,
                       batch_size=4, lr=1e-3, head_lr=1e-2, seed=0)
        options.update(kwargs)
        return LoraStudent(stream, test, **options)

    def test_only_adapters_and_head_train_and_start_uniform(self):
        student = self.student(images(4, 1), images(2, 2))
        trainable = [n for n, p in student.model.named_parameters() if p.requires_grad]
        self.assertTrue(trainable)
        self.assertTrue(all("lora_" in n for n in trainable))
        self.assertTrue(all("language_model" in n for n in trainable))
        self.assertFalse(any("visual" in n for n in trainable))
        np.testing.assert_allclose(student.predict_test(), 0.25)
        self.assertGreater(student.state()["trainable_lora_parameters"], 0)

    def test_fit_moves_predictions_toward_targets(self):
        stream = images(8, 3)
        targets = np.eye(4)[[0, 1, 2, 3, 0, 1, 2, 3]]
        student = self.student(stream, images(2, 4))
        for _ in range(4):
            student.fit(range(8), targets)
        predicted = np.stack([student.predict_stream(i) for i in range(8)])
        np.testing.assert_allclose(predicted.sum(1), 1, atol=1e-6)
        self.assertGreater((predicted * targets).sum(1).mean(), 0.4)  # above the uniform 0.25
        self.assertEqual(student.state()["updates"], 4)

    def test_adapter_receives_task_gradient(self):
        student = self.student(images(4, 11), images(2, 12), weight_decay=0.0)
        before = {n: p.detach().clone() for n, p in student.model.named_parameters()
                  if "lora_B" in n}
        student.fit(range(4), np.eye(4))
        after = dict(student.model.named_parameters())
        self.assertTrue(any(not torch.equal(value, after[name].detach())
                            for name, value in before.items()))
        self.assertTrue(all(p.grad is None for p in student.model.parameters()
                            if not p.requires_grad))

    def test_invalid_counts_are_rejected(self):
        from knock2see_vlm.lora import LoraStudent
        with self.assertRaises(ValueError):
            LoraStudent([], [], model=None, steps_per_update=0)
        with self.assertRaises(ValueError):
            LoraStudent([], [], model=None, heads=0)

    def test_ensemble_heads_start_uniform_then_differ_and_average(self):
        stream = images(8, 21)
        targets = np.eye(4)[[0, 1, 2, 3, 0, 1, 2, 3]]
        student = self.student(stream, images(3, 22), heads=3)
        np.testing.assert_allclose(student.predict_test(), 0.25)
        np.testing.assert_allclose(student.predict_stream_members(0), 0.25)
        self.assertEqual(student.predict_stream_members(0).shape, (3, 4))
        for _ in range(3):
            student.fit(range(8), targets)
        members = student.predict_stream_members(5)
        self.assertEqual(members.shape, (3, 4))
        np.testing.assert_allclose(members.sum(1), 1, atol=1e-6)
        np.testing.assert_allclose(student.predict_stream(5), members.mean(0), atol=1e-12)
        self.assertGreater(np.abs(members - members[0]).max(), 1e-3)        # heads differ
        masks = np.stack([student.bootstrap[i] for i in range(8)])
        self.assertTrue(set(np.unique(masks)) <= {0.0, 1.0})
        self.assertTrue(masks.any(1).all())                                  # every cup trains a head
        self.assertEqual(student.state()["heads"], 3)
        predicted = np.stack([student.predict_stream(i) for i in range(8)])
        self.assertGreater((predicted * targets).sum(1).mean(), 0.3)          # above the uniform 0.25

    def test_single_head_keeps_its_layout(self):
        student = self.student(images(4, 23), images(2, 24))
        self.assertEqual(tuple(student.head.weight.shape)[0], 4)
        self.assertEqual(float(student.head.weight.abs().sum()), 0.0)        # zero start, as before
        self.assertNotIn("heads", student.state())
        self.assertEqual(student.predict_stream_members(0).shape, (1, 4))

    def test_disagreement_rule_runs_in_the_online_loop(self):
        stream, labels = images(8, 25), np.array([0, 1, 2, 3, 0, 1, 2, 3])
        student = self.student(stream, images(4, 26), heads=3)
        teacher = FakeTeacher()
        result = run_student(student, labels, np.array([0, 1, 2, 3]), teacher,
                             Config(uncertainty="disagreement", update_every=4, eval_every=4))
        first = result["episodes"][:4]
        self.assertTrue(all(e["knocked"] and e["heads_disagree"] for e in first))  # uniform = no answer
        self.assertEqual(teacher.calls, sum(e["knocked"] for e in result["episodes"]))
        with tempfile.TemporaryDirectory() as directory:
            student.save(directory)
            head = torch.load(Path(directory) / "head.pt")
            self.assertEqual(tuple(head["head"]["weight"].shape)[0], 12)
            self.assertEqual(head["settings"]["heads"], 3)

    def test_runs_in_the_online_loop_and_saves(self):
        stream, labels = images(8, 5), np.array([0, 1, 2, 3, 0, 1, 2, 3])
        student = self.student(stream, images(4, 6))
        teacher = FakeTeacher()
        result = run_student(student, labels, np.array([0, 1, 2, 3]), teacher,
                             Config(probe="always", update_every=4, eval_every=4))
        self.assertEqual(teacher.calls, 8)
        self.assertEqual([c["episode"] for c in result["curve"]], [0, 4, 8])
        self.assertEqual(result["head_state"]["updates"], 2)
        with tempfile.TemporaryDirectory() as directory:
            student.save(directory)
            self.assertTrue((Path(directory) / "adapter" / "adapter_config.json").exists())
            self.assertTrue((Path(directory) / "head.pt").exists())


if __name__ == "__main__":
    unittest.main()

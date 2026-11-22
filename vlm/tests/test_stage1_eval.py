import io
import json
import math
import unittest

import numpy as np

from knock2see_vlm.learning import entropy, fuse
from knock2see_vlm.predictor import MATERIALS, build_prompt
from knock2see_vlm.stage1_eval import (arm_probabilities, evaluate, knocks_used, load_images,
                                       metrics, rule_names)


class FakePredictor:
    """Vision-only: uniform-ish towards glass. With audio: moves toward the mean audio."""

    def __init__(self):
        self.calls = []

    def predict_proba(self, image, audio_history=None):
        build_prompt(audio_history)  # same evidence contract as the real predictor
        self.calls.append((image, len(audio_history or [])))
        p = np.array([0.2, 0.5, 0.1, 0.2])
        if audio_history:
            mean = np.mean([[h[m] for m in MATERIALS] for h in audio_history], axis=0)
            p = 0.3 * p + 0.7 * mean
        return dict(zip(MATERIALS, (p / p.sum()).tolist()))


class FakeTeacher:
    """Correct with probability 0.75 per draw; ids are unique per draw."""

    def __init__(self):
        self.rng, self.excluded = np.random.default_rng(0), []

    def knock(self, material, exclude=()):
        self.excluded.append(list(exclude))
        truth = MATERIALS.index(material)
        label = truth if self.rng.random() < 0.75 else (truth + 1) % 4
        probs = np.full(4, 0.1)
        probs[label] = 0.7
        return probs, f"{material}-{self.rng.integers(10**9)}"


class RuleTests(unittest.TestCase):
    def test_rule_names(self):
        self.assertEqual(rule_names(2, [0.5]), ["never", "always_1", "always_2", "uncertainty_0.5"])

    def test_uncertainty_matches_policy_inclusive_threshold(self):
        H = [1.0, 0.9, 0.4, 0.1]
        self.assertEqual(knocks_used(H, "uncertainty_0.5", 3), 2)
        self.assertEqual(knocks_used(H, "uncertainty_1.0", 3), 1)   # entropy == tau still knocks
        self.assertEqual(knocks_used(H, "uncertainty_1.1", 3), 0)
        self.assertEqual(knocks_used(H, "uncertainty_0.0", 3), 3)   # budget reached
        self.assertEqual(knocks_used(H, "never", 3), 0)
        self.assertEqual(knocks_used(H, "always_2", 3), 2)
        with self.assertRaises(ValueError):
            knocks_used(H, "sometimes_1", 3)

    def test_arms(self):
        P = np.array([[0.1, 0.6, 0.2, 0.1], [0.7, 0.1, 0.1, 0.1], [0.8, 0.1, 0.05, 0.05]])
        A = np.array([[0.6, 0.2, 0.1, 0.1], [0.4, 0.4, 0.1, 0.1]])
        np.testing.assert_allclose(arm_probabilities("vlm", P, A, 2), P[2])
        np.testing.assert_allclose(arm_probabilities("audio", P, A, 0), P[0])
        np.testing.assert_allclose(arm_probabilities("audio", P, A, 2), A.mean(0))
        np.testing.assert_allclose(arm_probabilities("product", P, A, 1), fuse(P[0], A[0]))

    def test_metrics_counts(self):
        y = np.array([0, 1, 2, 3])
        initial = np.eye(4)[[0, 0, 2, 3]]          # right, wrong, right, right
        final = np.eye(4)[[0, 1, 1, 3]] * 0.9 + 0.025  # right, fixed, broken, right
        m = metrics(final, initial, y, [0, 1, 2, 0])
        self.assertEqual(m["accuracy"], 0.75)
        self.assertEqual(m["fixed"], 0.25)
        self.assertEqual(m["broken"], 0.25)
        self.assertEqual(m["changed"], 0.5)
        self.assertEqual(m["confident_error"], 0.25)
        self.assertEqual(m["mean_knocks"], 0.75)
        self.assertEqual(m["confusion_true_by_predicted"][2][1], 1)


class EvaluateTests(unittest.TestCase):
    def run_once(self, seeds=(0, 1)):
        predictor, teacher = FakePredictor(), FakeTeacher()
        labels = [0, 1, 2, 3, 0, 1, 2, 3]
        log = io.StringIO()
        result = evaluate(predictor, teacher, [f"img{i}" for i in range(8)], labels,
                          [f"k{i}" for i in range(8)], max_knocks=2, taus=[0.5, math.log(4)],
                          seeds=list(seeds), trajectory_log=log, progress_every=0)
        return result, predictor, teacher, log.getvalue().splitlines()

    def test_structure_and_call_count(self):
        result, predictor, teacher, lines = self.run_once()
        # 8 vision-only calls once, then 2 audio-conditioned calls per cup and seed.
        self.assertEqual(len(predictor.calls), 8 + 2 * 8 * 2)
        self.assertEqual(sorted({n for _, n in predictor.calls}), [0, 1, 2])
        self.assertEqual(len(lines), 16)
        self.assertEqual(set(result["summary"]), {"vlm", "product", "audio"})
        self.assertIn(f"uncertainty_{math.log(4)!r}", result["rules"])
        never = [run["vlm"]["never"]["accuracy"] for run in result["per_seed"]]
        self.assertEqual(never[0], never[1])  # vision-only is seed-independent
        # The second knock of a cup excludes the first recording.
        self.assertTrue(any(len(e) == 1 for e in teacher.excluded))

    def test_seed_reproducible_and_order_free(self):
        a, *_ , lines_a = self.run_once(seeds=(3,))
        b, *_ , lines_b = self.run_once(seeds=(3,))
        self.assertEqual(lines_a, lines_b)
        self.assertEqual(a["summary"], b["summary"])
        record = json.loads(lines_a[0])
        self.assertEqual(len(record["vlm"]), 3)
        self.assertEqual(len(record["audio"]), 2)
        np.testing.assert_allclose(record["vlm_entropy"], entropy(np.array(record["vlm"])))

    def test_uniform_tau_never_knocks(self):
        result, *_ = self.run_once()
        # entropy can never reach ln 4 for these non-uniform scores, so the rule never knocks.
        self.assertEqual(result["summary"]["vlm"][f"uncertainty_{math.log(4)!r}"]["mean_knocks"]["mean"], 0.0)

    def test_rejects_bad_tau(self):
        with self.assertRaises(ValueError):
            evaluate(FakePredictor(), FakeTeacher(), ["a"], [0], ["k"], 1, [2.0], [0])



class ViewTests(unittest.TestCase):
    def test_full_and_crop(self):
        import tempfile
        from pathlib import Path
        from PIL import Image
        from knock2see_vlm.dataset import cup_dir
        from knock2see_vlm.features import views
        with tempfile.TemporaryDirectory() as tmp:
            record = {"cue_strength": 1.0, "split": "test", "index": 0, "image": "/missing.png"}
            folder = cup_dir(tmp, 1.0, "test", 0)
            folder.mkdir(parents=True)
            pixels = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(folder / "rgb.png")
            full, = load_images(tmp, [record], "full")
            crop, = load_images(tmp, [record], "crop")
            np.testing.assert_array_equal(np.asarray(full), pixels)
            expected = views(Image.fromarray(pixels))["crop"]
            self.assertEqual(crop.size, (256, 256))
            np.testing.assert_array_equal(np.asarray(crop), np.asarray(expected))
            with self.assertRaises(ValueError):
                load_images(tmp, [record], "side")


if __name__ == "__main__":
    unittest.main()

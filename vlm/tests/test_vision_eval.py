import unittest

import numpy as np

from knock2see_vlm.predictor import MATERIALS
from knock2see_vlm.vision_eval import content_free_images, correct, evaluate, metrics


class VisionEvalTests(unittest.TestCase):
    def test_metrics_confusion_rows_are_truth(self):
        P = np.eye(4)[[0, 1, 1, 3]]
        m = metrics(P, [0, 1, 2, 3])
        self.assertAlmostEqual(m["accuracy"], 0.75)
        self.assertEqual(m["confusion"][2][1], 1)
        self.assertEqual(m["predicted_counts"]["glass"], 2)
        self.assertEqual(m["per_class_accuracy"]["metal"], 0.0)

    def test_correction_removes_a_constant_label_preference(self):
        # Every cup leans to glass, but the true label is always the second-highest score.
        y = np.repeat(np.arange(4), 5)
        bias = np.array([0.1, 0.6, 0.15, 0.15])
        P = bias + 0.05 * np.eye(4)[y]
        P = P / P.sum(1, keepdims=True)
        variants, batch_prior = evaluate(P, y, bias)
        self.assertAlmostEqual(variants["raw"]["accuracy"], 0.25)
        self.assertAlmostEqual(variants["content_free"]["accuracy"], 1.0)
        self.assertAlmostEqual(variants["batch"]["accuracy"], 1.0)
        self.assertEqual(len(batch_prior), len(MATERIALS))

    def test_correct_rejects_bad_priors_and_keeps_rows_normalized(self):
        Q = correct([[0.2, 0.3, 0.4, 0.1]], [0.25, 0.25, 0.25, 0.25])
        np.testing.assert_allclose(Q.sum(1), 1.0)
        with self.assertRaises(ValueError):
            correct([[0.25] * 4], [0.0, 0.5, 0.25, 0.25])

    def test_content_free_images(self):
        images = content_free_images((256, 256))
        self.assertEqual([im.getpixel((0, 0)) for im in images], [(128,) * 3, (0,) * 3, (255,) * 3])


if __name__ == "__main__":
    unittest.main()

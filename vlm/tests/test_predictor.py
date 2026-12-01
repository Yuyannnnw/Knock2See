"""Scoring checks use synthetic logits, not pretrained model inference."""
import importlib.util
import json
import math
from types import SimpleNamespace
import unittest

import numpy as np
from knock2see_vlm.predictor import (
    MATERIALS, QwenMaterialPredictor, answer_log_likelihood, build_prompt,
)


class PromptTests(unittest.TestCase):
    def test_history_is_uncertain_complete_and_allowlisted(self):
        history = [dict(zip(MATERIALS, [.1, .2, .3, .4])), dict.fromkeys(MATERIALS, .25)]
        text = build_prompt(history)
        for prompt in (text, build_prompt()):
            self.assertIn("bird's-eye view", prompt)
            self.assertIn("robot arm's wrist", prompt)
        for camera in ("overview", "agentview"):
            self.assertNotIn("wrist", build_prompt(camera=camera))
        self.assertIn('not ground truth', text)
        self.assertIn('correlated', text)
        self.assertIn(json.dumps(history), text)
        with self.assertRaises(ValueError):
            build_prompt([{**history[0], 'true_material': 'glass'}])


@unittest.skipUnless(importlib.util.find_spec('torch'), 'requires optional torch dependency')
class ScoringTests(unittest.TestCase):
    def test_multitoken_shift_prompt_mask_and_sum(self):
        import torch
        # Context [1,2,3], two answer tokens [4,5] plus end token [6].
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        logits = torch.zeros(1, 6, 8)
        logits[0, 2, 4] = 1
        logits[0, 3, 5] = 2
        logits[0, 4, 6] = 3
        logits[0, :2, :] = 900  # Irrelevant prompt logits.
        logits[0, 5, :] = -900  # Irrelevant prediction after the end token.
        expected = sum(v - math.log(math.exp(v) + 7) for v in [1, 2, 3])
        self.assertAlmostEqual(answer_log_likelihood(logits, ids, 3), expected, places=5)
        self.assertAlmostEqual(answer_log_likelihood(logits[:, -4:], ids, 3), expected, places=5)

    def test_predictor_processes_all_candidates_and_history_without_gradients(self):
        import torch
        tails = {'ceramic': [4, 5], 'glass': [6], 'metal': [7], 'plastic': [8, 9]}
        calls, prompts = [], []

        class Batch(dict):
            def to(self, device):
                return self

        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                prompts.append(messages)
                return 'PREFIX'

            def __call__(self, text, images, return_tensors):
                answer = text[0][len('PREFIX'):].removesuffix('<|im_end|>')
                tokens = [1, 2, 3] + (tails[answer] + [10] if answer else [])
                return Batch(input_ids=torch.tensor([tokens]), attention_mask=torch.ones(1, len(tokens)))

        class Model:
            device = 'cpu'

            def __call__(self, input_ids, attention_mask, use_cache, logits_to_keep):
                self_check = (torch.is_grad_enabled(), use_cache, input_ids.tolist())
                calls.append(self_check)
                return SimpleNamespace(logits=torch.zeros(1, logits_to_keep, 12))

        predictor = object.__new__(QwenMaterialPredictor)
        predictor.camera = "robot0_eye_in_hand"
        predictor.processor, predictor.model, predictor.temperature = Processor(), Model(), 1.0
        history = [dict.fromkeys(MATERIALS, .25)]
        result = predictor.predict_proba(np.zeros((8, 8, 3), dtype=np.uint8), history)
        self.assertEqual(list(result), list(MATERIALS))
        self.assertAlmostEqual(sum(result.values()), 1)
        self.assertAlmostEqual(result['glass'] / result['ceramic'], 12, places=4)
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(not grad and not cache for grad, cache, _ in calls))
        self.assertIn(json.dumps(history), prompts[0][0]['content'][1]['text'])
        with self.assertRaises(ValueError):
            predictor.predict_proba(np.zeros((8, 8, 3)))


if __name__ == '__main__':
    unittest.main()

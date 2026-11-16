"""Integration tests with real episode semantics and explicitly mocked robot/VLM."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from knock2see_sim.episode import Knock2SeeEnv
from knock2see_sim.primitives import PrimitiveResult
from knock2see_vlm.policy import run_episode
from knock2see_vlm.predictor import MATERIALS, build_prompt, entropy

UNIFORM = dict.fromkeys(MATERIALS, .25)
METAL = dict(zip(MATERIALS, [.01, .01, .97, .01]))
GLASS = dict(zip(MATERIALS, [.01, .97, .01, .01]))


class Predictor:
    metadata = {'predictor': 'TEST_MOCK'}

    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.inputs = []

    def predict_proba(self, image, audio_history=None):
        self.inputs.append((image.copy(), deepcopy(audio_history)))
        return next(self.outputs)


class Sim:
    def __init__(self):
        self.sim = self
        self.frame = 0

    def reset(self, seed=None):
        self.frame = 0

    def render(self, width, height, camera_name):
        return np.full((height, width, 3), self.frame, dtype=np.uint8)

    def close(self):
        pass


class Runner:
    def __init__(self, sim):
        self.sim = sim
        self.calls = []
        self.audio = []
        self.fail = False
        self.sort_fail = False
        self.crash = False

    def run(self, action):
        self.calls.append(action)
        self.sim.frame += 1
        if self.crash:
            raise RuntimeError('private simulation error')
        success = not (self.fail if action == 'knock' else self.sort_fail)
        info = {}
        if action == 'knock':
            info['audio'] = self.audio.pop(0) if self.audio else audio(str(len(self.calls)))
        return PrimitiveResult(action, success, 'private details', 1, info)


def audio(identity, probs=GLASS):
    return {'status': 'ok', 'clip_id': 'glass/private_' + identity + '.wav',
            'waveform_sha256': identity, 'probabilities': probs}


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'cup.xml').write_text('<mujoco/>')
        (self.root / 'meta.json').write_text('{"material":"glass"}')
        self.sim = Sim()
        self.runner = Runner(self.sim)
        patch('knock2see_sim.episode.make_env', return_value=self.sim).start()
        patch('knock2see_sim.episode.SkillRunner', return_value=self.runner).start()
        self.addCleanup(patch.stopall)

    def env(self, **kwargs):
        env = Knock2SeeEnv(cup_catalog={'SECRET': self.root / 'cup.xml'}, image_size=8,
                          log_dir=self.root / 'logs', **kwargs)
        self.addCleanup(env.close)
        return env

    def test_never_knock_and_low_entropy(self):
        for policy, probs in [('never_knock', UNIFORM), ('uncertainty', METAL)]:
            self.runner.calls.clear()
            predictor = Predictor([probs])
            result = run_episode(self.env(), predictor, policy=policy)
            self.assertEqual(len(predictor.inputs), 1)
            self.assertEqual(len(self.runner.calls), 1)
            self.assertTrue(self.runner.calls[0].startswith('sort_'))
            self.assertEqual(result['knock_count'], 0)
            self.assertFalse(result['forced_by_knock_budget'])

    def test_full_history_fixed_image_and_vlm_final_decision(self):
        predictor = Predictor([UNIFORM, UNIFORM, METAL])
        result = run_episode(self.env(), predictor)
        self.assertEqual(self.runner.calls, ['knock', 'knock', 'sort_metal'])
        self.assertEqual([len(h or []) for _, h in predictor.inputs], [0, 1, 2])
        for image, _ in predictor.inputs:
            self.assertTrue((image == 0).all())
        self.assertEqual(result['audio_history'], [GLASS, GLASS])
        self.assertEqual(result['initial_prediction']['probabilities'], UNIFORM)
        self.assertEqual(result['final_vlm_material'], 'metal')
        self.assertFalse(result['result']['classification_correct'])
        self.assertTrue(result['result']['physical_success'])
        rows = [json.loads(r) for r in (self.root / 'logs/episodes.jsonl').read_text().splitlines()]
        self.assertEqual(sum(r['event'] == 'vlm_prediction' for r in rows), 3)
        self.assertEqual(sum(r['event'] == 'vlm_knock' for r in rows), 2)
        self.assertEqual(rows[-1]['event'], 'vlm_summary')
        self.assertTrue(Path(rows[0]['initial_rgb_path']).is_file())
        self.assertNotIn('SECRET', build_prompt(result['audio_history']))
        self.assertNotIn('private', build_prompt(result['audio_history']))

    def test_budget_exhaustion_and_zero_budget(self):
        for budget in (0, 3):
            self.runner.calls.clear()
            result = run_episode(self.env(), Predictor([UNIFORM] * 4), max_knocks_per_object=budget)
            self.assertEqual(result['knock_attempts'], budget)
            self.assertEqual(self.runner.calls[-1], 'sort_ceramic')
            self.assertTrue(result['forced_by_knock_budget'])
            self.assertTrue(result['knock_budget_exhausted'])

    def test_duplicate_recording_is_not_new_evidence(self):
        self.runner.audio = [audio('same'), audio('same'), audio('new')]
        predictor = Predictor([UNIFORM, UNIFORM, METAL])
        result = run_episode(self.env(), predictor)
        self.assertEqual([len(h or []) for _, h in predictor.inputs], [0, 1, 2])
        self.assertEqual(result['knock_count'], 3)
        self.assertEqual(result['knocks'][1]['audio_status'], 'duplicate')
        self.assertFalse(result['knocks'][1]['prediction_updated'])
        self.assertIsNone(result['knocks'][1]['audio_probabilities'])
        self.assertFalse(result['forced_by_knock_budget'])
        self.assertTrue(result['knock_budget_exhausted'])

    def test_failure_and_missing_audio_sort_latest(self):
        for mode in ('failure', 'missing', 'no_identity', 'malformed'):
            self.runner.calls.clear()
            self.runner.fail = mode == 'failure'
            self.runner.audio = [{'status': 'unavailable'}] if mode == 'missing' else [audio('x')]
            if mode == 'no_identity':
                self.runner.audio = [{'status': 'ok', 'probabilities': GLASS}]
            if mode == 'malformed':
                self.runner.audio = [audio('x', dict.fromkeys(MATERIALS, float('nan'))) ]
            result = run_episode(self.env(), Predictor([UNIFORM]))
            self.assertEqual(self.runner.calls, ['knock', 'sort_ceramic'])
            self.assertEqual(result['audio_history'], [])
            self.assertFalse(result['forced_by_knock_budget'])

    def test_action_budget_reserved_and_knock_disabled(self):
        result = run_episode(self.env(max_actions=1), Predictor([UNIFORM]))
        self.assertEqual(self.runner.calls, ['sort_ceramic'])
        self.assertEqual(result['stop_reason'], 'action_budget')
        self.runner.calls.clear()
        result = run_episode(self.env(allow_knock=False), Predictor([UNIFORM]))
        self.assertEqual(self.runner.calls, ['sort_ceramic'])
        self.assertEqual(result['stop_reason'], 'knock_disabled')

    def test_terminal_knock_does_not_sort_and_sort_failure_recorded(self):
        self.runner.crash = True
        result = run_episode(self.env(), Predictor([UNIFORM]))
        self.assertEqual(self.runner.calls, ['knock'])
        self.assertFalse(result['pipeline_complete'])
        self.assertTrue(result['result']['truncated'])
        self.runner.crash = False
        self.runner.sort_fail = True
        result = run_episode(self.env(), Predictor([METAL]))
        self.assertFalse(result['result']['physical_success'])
        self.assertFalse(result['pipeline_complete'])

    def test_invalid_prediction_aborts_without_sorting(self):
        env = self.env()
        with self.assertRaises(ValueError):
            run_episode(env, Predictor([{'glass': 1}]))
        self.assertEqual(self.runner.calls, [])
        self.assertTrue(env.get_episode_result()['truncated'])

    def test_duplicate_tracking_resets(self):
        env = self.env()
        self.runner.audio = [audio('same'), audio('same')]
        for _ in range(2):
            result = run_episode(env, Predictor([UNIFORM, METAL]))
            self.assertEqual(len(result['audio_history']), 1)

    def test_validation(self):
        self.assertAlmostEqual(entropy(UNIFORM), np.log(4))
        self.assertEqual(entropy(dict(zip(MATERIALS, [1, 0, 0, 0]))), 0)
        for kwargs in ({'entropy_threshold': float('nan')}, {'entropy_threshold': -1},
                       {'max_knocks_per_object': -1}, {'policy': 'unknown'}):
            with self.assertRaises(ValueError):
                run_episode(self.env(), Predictor([]), **kwargs)


if __name__ == '__main__':
    unittest.main()

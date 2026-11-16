"""Fast tests for policy privacy, episode semantics, failures and private logging."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from knock2see_sim.episode import ACTIONS, Knock2SeeEnv
from knock2see_sim.primitives import PrimitiveResult

SECRET = 'private_glass_93_GreenGoblet'


class FakeSim:
    def __init__(self):
        self.sim = self
        self.frame = 0
        self.closed = False
        self.render_error = False

    def reset(self, seed=None):
        self.frame = 0
        self.seed = seed

    def render(self, *, width, height, camera_name):
        if self.render_error:
            raise RuntimeError(SECRET)
        return np.full((height, width, 3), self.frame, dtype=np.uint8)

    def close(self):
        self.closed = True


class FakeRunner:
    def __init__(self, sim):
        self.sim = sim
        self.calls = []
        self.outcomes = []

    def run(self, action):
        self.calls.append(action)
        self.sim.frame += 1
        if self.outcomes:
            result = self.outcomes.pop(0)
            if isinstance(result, Exception):
                raise result
            return result
        info = {'true_material': SECRET, 'object_position': [1, 2, 3]}
        if action == 'knock':
            info['audio'] = {'status': 'ok', 'probabilities': {
                'plastic': 0.05, 'metal': 0.05, 'glass': 0.85, 'ceramic': 0.05},
                'confidence': 0.85, 'clip_id': f'glass/test/{SECRET}.wav',
                'source_object': SECRET, 'true_material': SECRET}
        return PrimitiveResult(action, True, SECRET, 10, info)


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cups = {}
        for material in ('ceramic', 'glass'):
            folder = self.root / material
            folder.mkdir()
            (folder / 'cup.xml').write_text('<mujoco/>')
            (folder / 'meta.json').write_text(json.dumps({'material': material, 'id': SECRET}))
            self.cups[material] = folder / 'cup.xml'
        self.sim = FakeSim()
        self.runner = FakeRunner(self.sim)
        self.make = patch('knock2see_sim.episode.make_env', return_value=self.sim).start()
        patch('knock2see_sim.episode.SkillRunner', return_value=self.runner).start()
        self.addCleanup(patch.stopall)

    def env(self, **kwargs):
        env = Knock2SeeEnv(cup_catalog=self.cups, image_size=8, **kwargs)
        self.addCleanup(env.close)
        return env

    def assert_safe(self, obs, info):
        expected = {'rgb', 'initial_rgb', 'pre_action_rgb', 'pre_knock_rgb', 'last_action',
                    'last_action_success', 'last_action_error', 'audio_probabilities',
                    'audio_confidence', 'audio_entropy', 'knock_count', 'step_count', 'available_actions'}
        self.assertEqual(set(obs), expected)
        self.assertEqual(set(info), {'error', 'audio_status', 'termination_reason', 'rgb_is_current'})
        text = json.dumps({k: v for k, v in obs.items() if not isinstance(v, np.ndarray)}) + json.dumps(info)
        for forbidden in (SECRET, 'cup_id', 'true_material', 'object_position', '.wav', '.xml', str(self.root)):
            self.assertNotIn(forbidden, text)

    def test_complete_episode_and_private_logs(self):
        env = self.env(log_dir=self.root / 'logs')
        obs, info = env.reset(seed=42, cup_id='ceramic')
        self.assert_safe(obs, info)
        self.assertIsNone(obs['audio_probabilities'])
        self.assertIsNone(obs['pre_knock_rgb'])
        self.assertEqual(obs['available_actions'], list(ACTIONS))
        initial = obs['rgb'].copy()
        obs, reward, term, trunc, info = env.step('pick')
        self.assertEqual((reward, term, trunc), (0, False, False))
        np.testing.assert_array_equal(obs['pre_action_rgb'], initial)
        obs, _, _, _, info = env.step('knock')
        self.assert_safe(obs, info)
        self.assertEqual(list(obs['audio_probabilities']), ['ceramic', 'glass', 'metal', 'plastic'])
        self.assertEqual(obs['knock_count'], 1)
        np.testing.assert_array_equal(obs['initial_rgb'], initial)
        self.assertTrue((obs['pre_knock_rgb'] == 1).all())
        obs, _, term, trunc, info = env.step('sort_glass')
        self.assert_safe(obs, info)
        self.assertEqual((term, trunc, obs['available_actions']), (True, False, []))
        result = env.get_episode_result()
        self.assertFalse(result['classification_correct'])
        self.assertTrue(result['physical_success'])
        self.assertEqual(result['num_actions'], 3)
        with self.assertRaises(RuntimeError):
            env.step('pick')
        env.close()
        logs = [json.loads(line) for line in (self.root / 'logs/episodes.jsonl').read_text().splitlines()]
        self.assertEqual([r['event'] for r in logs], ['reset', 'action', 'action', 'action', 'end'])
        self.assertEqual(logs[0]['true_material'], 'ceramic')
        self.assertIn(SECRET, logs[2]['audio']['clip_id'])
        self.assertTrue(Path(logs[2]['pre_knock_rgb_path']).is_file())
        self.assertTrue(Path(logs[2]['rgb_path']).is_file())
        self.assertTrue(logs[-1]['physical_success'])
        self.assertFalse(logs[-1]['classification_correct'])

    def test_invalid_actions_consume_budget_without_execution(self):
        env = self.env(max_actions=2)
        env.reset(seed=1)
        obs, _, term, trunc, info = env.step({'invalid': SECRET})
        self.assert_safe(obs, info)
        self.assertEqual(info['error'], 'invalid_action')
        self.assertIsNone(obs['last_action'])
        self.assertEqual((term, trunc), (False, False))
        obs, _, term, trunc, info = env.step('sort_unknown')
        self.assertEqual((term, trunc), (False, True))
        self.assertEqual(info['termination_reason'], 'action_limit')
        self.assertEqual(self.runner.calls, [])

    def test_skills_auto_pick_and_failed_sort_is_terminal(self):
        env = self.env()
        env.reset(cup_id='glass')
        self.runner.outcomes = [PrimitiveResult('sort_glass', False, SECRET, 4)]
        obs, _, term, trunc, info = env.step('sort_glass')
        self.assert_safe(obs, info)
        self.assertEqual(self.runner.calls, ['sort_glass'])
        self.assertEqual((term, trunc), (True, False))
        self.assertFalse(obs['last_action_success'])
        self.assertTrue(env.get_episode_result()['classification_correct'])
        self.assertFalse(env.get_episode_result()['physical_success'])

    def test_knock_directly_retry_failures_and_audio_unavailable(self):
        env = self.env()
        env.reset()
        self.runner.outcomes = [PrimitiveResult('knock', False, SECRET, 2)]
        obs, _, term, trunc, info = env.step('knock')
        self.assert_safe(obs, info)
        self.assertEqual((term, trunc, obs['knock_count']), (False, False, 0))
        self.assertIsNone(obs['audio_probabilities'])
        obs, _, _, _, _ = env.step('knock')
        self.assertEqual(obs['knock_count'], 1)
        self.assertTrue((obs['pre_knock_rgb'] == 1).all())
        self.runner.outcomes = [PrimitiveResult('knock', True, 'ok', 2,
                               {'audio': {'status': 'unavailable', 'message': SECRET}})]
        obs, _, _, _, info = env.step('knock')
        self.assert_safe(obs, info)
        self.assertTrue(obs['last_action_success'])
        self.assertEqual(obs['knock_count'], 2)
        self.assertIsNone(obs['audio_probabilities'])
        self.assertEqual(info['audio_status'], 'unavailable')

    def test_malformed_audio_cannot_leak_or_count_as_valid(self):
        env = self.env(log_dir=self.root / "logs")
        env.reset()
        self.runner.outcomes = [PrimitiveResult('knock', True, SECRET, 2, {
            'audio': {'status': 'ok', 'probabilities': {m: float('nan') for m in
                      ('ceramic', 'glass', 'metal', 'plastic')}}})]
        obs, _, _, _, info = env.step('knock')
        self.assert_safe(obs, info)
        self.assertIsNone(obs['audio_probabilities'])
        self.assertEqual(obs['knock_count'], 1)
        self.runner.outcomes = [PrimitiveResult('knock', True, SECRET, 2, {'audio': None})]
        obs, _, _, _, info = env.step('knock')
        self.assert_safe(obs, info)
        self.assertTrue(obs['last_action_success'])
        self.assertIsNone(obs['audio_probabilities'])
        self.assertEqual(obs['knock_count'], 2)

    def test_execution_exception_and_stale_render_are_explicit(self):
        env = self.env()
        env.reset()
        self.runner.outcomes = [RuntimeError(SECRET)]
        obs, _, term, trunc, info = env.step('pick')
        self.assert_safe(obs, info)
        self.assertEqual((term, trunc, info['error']), (False, True, 'execution_error'))
        env.reset()
        self.sim.render_error = True
        obs, _, _, trunc, info = env.step('pick')
        self.assert_safe(obs, info)
        self.assertTrue(trunc)
        self.assertFalse(info['rgb_is_current'])
        self.assertEqual(info['error'], 'observation_error')

    def test_reset_clears_state_and_replays_cup_selection(self):
        env = self.env()
        env.reset(seed=42)
        cup = env.get_episode_result()['cup_id']
        obs, _, _, _, _ = env.step('knock')
        obs['rgb'][:] = 255
        obs['audio_probabilities']['glass'] = 0
        obs, _, _, _, _ = env.step('pick')
        self.assertEqual(obs['audio_probabilities']['glass'], .85)
        self.assertFalse((obs['pre_action_rgb'] == 255).any())
        obs, info = env.reset(seed=42)
        self.assert_safe(obs, info)
        self.assertEqual(env.get_episode_result()['cup_id'], cup)
        self.assertEqual((obs['step_count'], obs['knock_count']), (0, 0))
        self.assertIsNone(obs['audio_probabilities'])
        self.assertIsNone(obs['last_action'])
        self.assertIsNone(obs['pre_knock_rgb'])

    def test_vision_only_and_costs(self):
        env = self.env(allow_knock=False, action_cost=.1, knock_cost=.2)
        obs, _ = env.reset()
        self.assertNotIn('knock', obs['available_actions'])
        obs, reward, _, _, _ = env.step('knock')
        self.assertEqual(reward, -.1)
        self.assertIsNone(obs['audio_probabilities'])
        self.assertEqual(self.runner.calls, [])
        env.close()
        env = self.env(action_cost=.1, knock_cost=.2, max_actions=1)
        env.reset()
        _, reward, term, trunc, _ = env.step('knock')
        self.assertAlmostEqual(reward, -.3)
        self.assertEqual((term, trunc), (False, True))

    def test_abort_and_reset_failure_logging(self):
        env = self.env(log_dir=self.root / 'logs')
        env.reset()
        result = env.abort()
        self.assertEqual(result['termination_reason'], 'aborted')
        self.assertTrue(result['truncated'])
        self.assertIsNone(result['predicted_material'])
        self.assertEqual(env.abort(), result)
        self.sim.render_error = True
        with self.assertRaises(RuntimeError):
            env.reset()
        with self.assertRaises(RuntimeError):
            env.step('pick')
        logs = [json.loads(line) for line in (self.root / 'logs/episodes.jsonl').read_text().splitlines()]
        self.assertEqual(logs[-1]['event'], 'reset_failed')
        self.assertEqual(logs[-1]['message'], SECRET)
        self.assertTrue(self.sim.closed)

    def test_sort_at_action_limit_terminates_without_truncation(self):
        env = self.env(max_actions=1)
        env.reset()
        _, _, term, trunc, _ = env.step('sort_glass')
        self.assertEqual((term, trunc), (True, False))

    def test_lifecycle_and_interrupted_episode_logging(self):
        env = self.env(log_dir=self.root / 'logs')
        with self.assertRaises(RuntimeError):
            env.step('pick')
        env.reset(seed=1)
        with self.assertRaises(ValueError):
            env.reset(cup_id='missing')
        env.reset(seed=2, options={'cup_id': 'glass'})
        env.close()
        env.close()
        with self.assertRaises(RuntimeError):
            env.reset()
        logs = [json.loads(line) for line in (self.root / 'logs/episodes.jsonl').read_text().splitlines()]
        ends = [r for r in logs if r['event'] == 'end']
        self.assertEqual([r['termination_reason'] for r in ends], ['reset', 'closed'])
        self.assertTrue(all(r['truncated'] for r in ends))


if __name__ == '__main__':
    unittest.main()

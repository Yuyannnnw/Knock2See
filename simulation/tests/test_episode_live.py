"""Opt-in real episode checks, without a browser or VLM."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np


@unittest.skipUnless(os.environ.get('KNOCK2SEE_EPISODE_TEST') == '1', 'requires MuJoCo and EGL')
class LiveEpisodeTests(unittest.TestCase):
    def test_replay_images_audio_sort_and_vision_only(self):
        os.environ.setdefault('MUJOCO_GL', 'egl')
        from cups.catalog import cup_catalog
        from knock2see_sim import Knock2SeeEnv
        catalog = {c['id']: c['path'] for c in cup_catalog()}
        chosen = 'browser:cup_0004'
        replay = []
        with tempfile.TemporaryDirectory() as directory:
            with Knock2SeeEnv(cup_catalog=catalog, image_size=96, log_dir=directory) as env:
                for _ in range(2):
                    obs, info = env.reset(seed=73, cup_id=chosen)
                    self.assertEqual(obs['rgb'].shape, (96, 96, 3))
                    self.assertIsNone(obs['audio_probabilities'])
                    initial = obs['rgb'].copy()
                    obs, _, _, _, _ = env.step('pick')
                    self.assertTrue(obs['last_action_success'])
                    before = obs['rgb'].copy()
                    obs, _, term, trunc, _ = env.step('knock')
                    self.assertTrue(obs['last_action_success'])
                    self.assertFalse(term or trunc)
                    self.assertIsNotNone(obs['audio_probabilities'])
                    np.testing.assert_array_equal(obs['pre_knock_rgb'], before)
                    np.testing.assert_array_equal(obs['initial_rgb'], initial)
                    replay.append((initial, dict(obs['audio_probabilities'])))
                    predicted = max(obs['audio_probabilities'], key=obs['audio_probabilities'].get)
                    obs, _, term, trunc, _ = env.step(f'sort_{predicted}')
                    self.assertEqual((term, trunc), (True, False))
                    self.assertTrue(obs['last_action_success'])
                    result = env.get_episode_result()
                    self.assertTrue(result['physical_success'])
                    self.assertEqual(result['classification_correct'], predicted == result['true_material'])
                    self.assertEqual((result['knock_count'], result['num_actions']), (1, 3))
            np.testing.assert_array_equal(replay[0][0], replay[1][0])
            self.assertEqual(replay[0][1], replay[1][1])
            rows = [json.loads(line) for line in (Path(directory) / 'episodes.jsonl').read_text().splitlines()]
            knocks = [r for r in rows if r.get('action') == 'knock']
            self.assertEqual(len(knocks), 2)
            self.assertEqual(knocks[0]['audio']['clip_id'], knocks[1]['audio']['clip_id'])
            self.assertTrue(all(Path(r['audio_path']).is_file() for r in knocks))
            self.assertTrue(all(Path(r['pre_knock_rgb_path']).is_file() for r in knocks))
            self.assertEqual(sum(r['event'] == 'end' for r in rows), 2)
            with Knock2SeeEnv(cup_catalog=catalog, image_size=96, allow_knock=False) as env:
                obs, _ = env.reset(seed=1, cup_id=chosen)
                self.assertNotIn('knock', obs['available_actions'])
                obs, _, term, trunc, info = env.step('knock')
                self.assertEqual(info['error'], 'invalid_action')
                self.assertIsNone(obs['audio_probabilities'])
                self.assertFalse(term or trunc)
                obs, _, term, trunc, _ = env.step('sort_glass')
                self.assertEqual((term, trunc), (True, False))
                self.assertTrue(obs['last_action_success'])
                self.assertIsNone(obs['audio_probabilities'])
                self.assertEqual(env.get_episode_result()['knock_count'], 0)

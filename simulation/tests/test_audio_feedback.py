"""Check material sampling, cache provenance, and browser-safe WAV conversion."""
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from knock2see_sim.audio_feedback import AudioFeedback


class AudioFeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = AudioFeedback(seed=7)

    def test_all_materials_include_every_split(self):
        for material, clips in self.pool.pools.items():
            self.assertEqual(len(clips), 2000)
            self.assertEqual({split: sum(c['split'] == split for c in clips)
                              for split in ('train', 'valid', 'test')},
                             {'train': 1600, 'valid': 200, 'test': 200})
            self.assertTrue(all(c['path'].startswith(material + '/') for c in clips))
            result = self.pool.sample(material)
            self.assertEqual(result['status'], 'ok')
            self.assertTrue(result['clip_id'].startswith(material + '/'))
            self.assertAlmostEqual(sum(result['probabilities'].values()), 1)
            with wave.open(io.BytesIO(self.pool.playback(result['audio_id']))) as wav:
                self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()), (1, 2, 22050))
                self.assertEqual(wav.getnframes(), 22050)
                import numpy as np
                pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2')
                self.assertLessEqual(abs(pcm).max(), 16384)

    def test_reproducible_sequence_and_fresh_draws(self):
        left, right = AudioFeedback(seed=42), AudioFeedback(seed=42)
        a = [left.sample('glass')['clip_id'] for _ in range(8)]
        b = [right.sample('glass')['clip_id'] for _ in range(8)]
        self.assertEqual(a, b)
        self.assertGreater(len(set(a)), 1)

    def test_invalid_material_and_unknown_audio_id(self):
        with self.assertRaises(ValueError):
            self.pool.sample(None)
        with self.assertRaises(KeyError):
            self.pool.playback('../../etc/passwd')

    def test_changed_checkpoint_rejects_cache(self):
        with patch('knock2see_sim.audio_feedback.sha256', return_value='changed'):
            with self.assertRaisesRegex(ValueError, 'checkpoint changed'):
                AudioFeedback()

    def test_changed_waveform_is_rejected(self):
        import numpy as np
        from scipy.io import wavfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'changed.wav'
            wavfile.write(path, 22050, np.zeros(22050, dtype=np.float32))
            clip = {**self.pool.pools['ceramic'][0], 'file': path}
            with self.assertRaisesRegex(ValueError, 'waveform changed'):
                self.pool._waveform(clip)

"""Material-matched RealImpact sampling and cached frozen-teacher feedback.

Sampling uses all train/valid/test clips uniformly within the selected material.
The shipped audit is a per-clip inference cache, not a new evaluation run.
"""

import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import wave
import warnings

MATERIALS = ("ceramic", "glass", "metal", "plastic")
AUDIO_ROOT = Path(__file__).resolve().parents[2] / "audio"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AudioFeedback:
    def __init__(self, seed=7, audio_root=AUDIO_ROOT):
        self.root = Path(audio_root)
        self.data = self.root / "data" / "realimpact"
        audit = self.root / "artifacts" / "full_database_audit"
        summary = json.loads((audit / "summary.json").read_text())
        self.checkpoint_hash = sha256(self.root / "artifacts" / "audio_teacher.pt")
        if self.checkpoint_hash != summary["checkpoint_sha256"]:
            raise ValueError("Audio checkpoint changed; regenerate the full-database prediction cache")
        if sha256(self.data / "clips.csv") != summary["manifest_sha256"]:
            raise ValueError("Audio manifest changed; regenerate the full-database prediction cache")
        with (audit / "predictions.csv").open(newline="") as stream:
            predictions = {r["path"]: r for r in csv.DictReader(stream)}
        self.pools = {material: [] for material in MATERIALS}
        self.clips = {}
        with (self.data / "clips.csv").open(newline="") as stream:
            for clip in csv.DictReader(stream):
                path = clip["path"]
                prediction = predictions.get(path)
                if (prediction is None or prediction["true_material"] != clip["material"]
                        or prediction["waveform_sha256"] != clip["sha256_float32"]):
                    raise ValueError(f"Missing or inconsistent audio prediction: {path}")
                resolved = (self.data / path).resolve()
                if self.data.resolve() not in resolved.parents:
                    raise ValueError("Audio manifest path escapes the dataset")
                probabilities = {m: float(prediction[f"p_{m}"]) for m in MATERIALS}
                if (any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities.values())
                        or not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-5)):
                    raise ValueError(f"Invalid audio probabilities: {path}")
                audio_id = hashlib.sha256(path.encode()).hexdigest()
                record = {"path": path, "file": resolved, "split": clip["split"],
                          "object_id": clip["object_id"], "audio_id": audio_id,
                          "waveform_sha256": clip["sha256_float32"], "probabilities": probabilities}
                self.pools[clip["material"]].append(record)
                self.clips[audio_id] = record
        if any(not clips for clips in self.pools.values()):
            raise ValueError("RealImpact requires recordings for all four materials")
        self.rng = random.Random(seed)

    @staticmethod
    def _waveform(clip):
        import numpy as np
        from scipy.io import wavfile
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"Chunk \(non-data\) not understood", category=wavfile.WavFileWarning)
            rate, samples = wavfile.read(clip["file"])
        samples = np.asarray(samples, dtype=np.float32)
        if hashlib.sha256(samples.tobytes()).hexdigest() != clip["waveform_sha256"]:
            raise ValueError(f"Audio waveform changed: {clip['path']}")
        if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
            raise ValueError("Expected finite mono RealImpact audio")
        return rate, samples

    def sample(self, material):
        if material not in self.pools:
            raise ValueError("Object has no supported material; choose a material-labelled cup")
        clip = self.rng.choice(self.pools[material])
        self._waveform(clip)  # Reject changed/missing WAVs rather than attaching stale predictions.
        probs = clip["probabilities"]
        label = max(probs, key=probs.get)
        entropy = -sum(p * math.log(p) for p in probs.values() if p > 0)
        ordered = sorted(probs.values())
        return {"status": "ok", "clip_id": clip["path"], "audio_id": clip["audio_id"],
                "waveform_sha256": clip["waveform_sha256"],
                "split": clip["split"], "source_object": clip["object_id"],
                "label": label, "probabilities": dict(probs), "confidence": probs[label],
                "entropy": entropy, "normalized_entropy": entropy / math.log(4),
                "margin": ordered[-1] - ordered[-2], "prediction_source": "frozen_teacher_cache",
                "checkpoint_sha256": self.checkpoint_hash}

    def playback(self, audio_id):
        """Browser-compatible PCM preview; original FLOAT WAVs can exceed ±1."""
        import numpy as np
        clip = self.clips[audio_id]
        rate, samples = self._waveform(clip)
        peak = float(np.max(np.abs(samples)))
        if peak:
            samples = samples * (0.5 / peak)
        pcm = (samples * 32767).astype('<i2')
        output = io.BytesIO()
        with wave.open(output, 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(pcm.tobytes())
        return output.getvalue()

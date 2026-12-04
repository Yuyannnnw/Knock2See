"""Audio-teacher knocks, by default restricted to recordings the teacher was not trained on.

Wraps the simulator's ``AudioFeedback`` (same per-clip teacher cache, same
material-matched pools), keeping only RealImpact ``valid`` and/or ``test`` clips: two
held-out objects per material, 200 clips each. The teacher never saw these in gradient
training. The default pool is ``test`` only (one object per material); keep ``valid`` for
tuning. The current teacher's seed search used test accuracy (``audio/README.md``), so its
accuracy on the test objects is optimistic; its errors there are mostly ceramic heard as glass.

Differences from the simulator, by design:
- one probe's recordings are drawn without replacement (distinct evidence), whereas the
  simulator draws with replacement and reports duplicates; with one knock per probe the
  two agree;
- WAV contents are not re-hashed per draw. ``AudioFeedback`` checks the checkpoint and
  manifest hashes against the cached predictions at construction; a full WAV audit is a
  separate one-time check.
Audio depends only on the struck material, as in the simulator, so knocks need no physics.

``allow_training_clips=True`` permits ``train`` for a training-inclusive ablation. The
all-split pool is lower-noise (93.66% audited accuracy), not noiseless. Main experiments use
valid/test only; ground-truth targets provide the clean-label control.
"""
import numpy as np

from .predictor import MATERIALS

HELD_OUT_SPLITS = ("valid", "test")
DEFAULT_SPLITS = ("test",)
ALL_SPLITS = ("train",) + HELD_OUT_SPLITS


class HeldOutTeacher:
    def __init__(self, splits=DEFAULT_SPLITS, seed=0, allow_training_clips=False):
        self.splits = tuple(splits)
        allowed = ALL_SPLITS if allow_training_clips else HELD_OUT_SPLITS
        if not self.splits or not set(self.splits) <= set(allowed):
            raise ValueError(f"Teacher splits must be a nonempty subset of {'/'.join(allowed)}"
                             + ("" if allow_training_clips else
                                " (train needs allow_training_clips, ablation only)"))
        from knock2see_sim.audio_feedback import AudioFeedback
        feedback = AudioFeedback(seed=seed)  # verifies checkpoint and manifest hashes
        self.pools = {}
        for material in MATERIALS:
            clips = [c for c in feedback.pools[material] if c["split"] in self.splits]
            if not clips:
                raise ValueError(f"No {material} clips in splits {self.splits}")
            self.pools[material] = (
                [c["audio_id"] for c in clips],
                np.array([[c["probabilities"][m] for m in MATERIALS] for c in clips]))
        self.rng = np.random.default_rng(seed)

    def knock(self, material, exclude=()):
        """Teacher probabilities (MATERIALS order) of one clip of ``material``, and its id."""
        ids, probs = self.pools[material]
        allowed = [k for k, audio_id in enumerate(ids) if audio_id not in exclude]
        if not allowed:
            raise ValueError("No unused recordings left for this material")
        k = allowed[self.rng.integers(len(allowed))]
        return probs[k].copy(), ids[k]

    def accuracy(self):
        """Top-1 accuracy of the teacher on each material's pool (diagnostic)."""
        return {m: float((self.pools[m][1].argmax(1) == i).mean()) for i, m in enumerate(MATERIALS)}

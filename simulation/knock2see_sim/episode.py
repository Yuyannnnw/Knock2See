"""Policy-safe, synchronous episodes over the existing simulator and skills.

Observations and info use an allowlist. Raw skill results, filenames, object metadata,
exception text and true labels are confined to diagnostics and optional private logs.
This follows reset/step tuple conventions without requiring Gymnasium.
"""
from copy import deepcopy
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import threading
import uuid

import numpy as np

from . import make_env
from .audio_feedback import AUDIO_ROOT, MATERIALS
from .primitives import SkillRunner

ACTIONS = ("pick", "knock", "sort_ceramic", "sort_glass", "sort_metal", "sort_plastic")
CAMERAS = ("overview", "agentview", "robot0_eye_in_hand")


class Knock2SeeEnv:
    """One material-sorting episode; one synchronous high-level action per step.

    ``cup_catalog`` maps private cup IDs to cup.xml paths. If omitted, reuse the
    browser's generated cups and discovered CLI dataset. ``allow_knock=False``
    supports vision-only runs. Rewards are only negative configurable action/knock
    costs; they never encode hidden classification correctness.

    Only pass obs/info to a policy. get_episode_result() and log_dir are privileged
    evaluator interfaces. Calls must use the same thread (MuJoCo owns its renderer).
    """

    def __init__(self, *, cup_catalog=None, camera="overview", image_size=256,
                 max_actions=6, allow_knock=True, log_dir=None,
                 action_cost=0.0, knock_cost=0.0):
        if camera not in CAMERAS:
            raise ValueError(f"camera must be one of {CAMERAS}")
        if type(image_size) is not int or image_size <= 0:
            raise ValueError("image_size must be a positive integer")
        if type(max_actions) is not int or max_actions <= 0:
            raise ValueError("max_actions must be a positive integer")
        if any(not math.isfinite(c) or c < 0 for c in (action_cost, knock_cost)):
            raise ValueError("action costs must be finite and nonnegative")
        self.camera, self.image_size = camera, image_size
        self.max_actions, self.allow_knock = max_actions, allow_knock
        self.action_cost, self.knock_cost = float(action_cost), float(knock_cost)
        self.log_dir = None if log_dir is None else Path(log_dir).resolve()
        self._catalog = None if cup_catalog is None else {
            str(key): Path(value).resolve() for key, value in cup_catalog.items()}
        self._sim = self._runner = None
        self._xml = None
        self._has_episode = self._active = self._closed = False
        self._owner = threading.get_ident()

    def _check_thread(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError("Use the episode environment on its owning thread")
        if self._closed:
            raise RuntimeError("Environment is closed")

    def reset(self, *, seed=None, cup_id=None, options=None):
        self._check_thread()
        if options is not None:
            if set(options) - {"cup_id"}:
                raise ValueError("Only cup_id is supported in reset options")
            if cup_id is not None and "cup_id" in options:
                raise ValueError("Specify cup_id directly or in options, not both")
            cup_id = options.get("cup_id", cup_id)
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError("seed must be a nonnegative integer")
        seed = random.SystemRandom().randrange(2**32) if seed is None else seed
        if self._catalog is None:
            from cups.catalog import cup_catalog
            self._catalog = {c["id"]: c["path"] for c in cup_catalog()}
        if not self._catalog:
            raise ValueError("Cup catalog must not be empty")
        if cup_id is None:
            cup_id = random.Random(seed).choice(sorted(self._catalog))
        if not isinstance(cup_id, str) or cup_id not in self._catalog:
            raise ValueError("Unknown cup_id")
        xml = self._catalog[cup_id]
        if not xml.is_file():
            raise FileNotFoundError(xml)
        metadata = json.loads((xml.parent / "meta.json").read_text())
        if metadata.get("material") not in MATERIALS:
            raise ValueError("Episodes require a cup with one of the four supported materials")
        if self._active:
            self._truncated = True
            self._reason = "reset"
            self._finish()
        self._has_episode = False
        self._episode_id = uuid.uuid4().hex
        self._seed, self._cup_id, self._material = seed, cup_id, metadata["material"]
        try:
            if self._sim is None or self._xml != xml:
                if self._sim is not None:
                    self._sim.close()
                    self._sim = None
                os.environ.setdefault("MUJOCO_GL", "egl")
                self._sim = make_env(camera_obs=False, offscreen_render=True, seed=seed,
                                     object_xml=xml)
                self._xml = xml
            self._sim.ignore_done = True
            self._sim.reset(seed=seed)
            self._runner = SkillRunner(self._sim)
            rgb = self._render()
        except Exception as exc:
            self._write({"event": "reset_failed", "cup_id": cup_id, "cup_xml": str(xml),
                         "true_material": self._material, "exception": type(exc).__name__,
                         "message": str(exc)})
            if self._sim is not None:
                self._sim.close()
                self._sim = None
            raise  # Reset failures are explicit; no stale episode observation is returned.
        self._num_actions = self._knock_count = 0
        self._last_action = self._last_success = self._last_error = None
        self._audio = None
        self._seen_audio = set()
        self._audio_status = "not_observed"
        self._predicted_material = self._physical_success = None
        self._terminated = self._truncated = False
        self._reason = None
        self._history = []
        self._rgb = rgb
        self._initial_rgb = rgb.copy()
        self._pre_action_rgb = None
        self._pre_knock_rgb = None
        self._pre_knock_path = None
        self._has_episode = self._active = True
        self._image_path = self._save_image(rgb, "000_rgb.png")
        self._initial_path = self._image_path
        self._write({"event": "reset", "cup_id": cup_id, "cup_xml": str(xml),
                     "true_material": self._material, "cup_metadata": metadata,
                     "camera": self.camera, "image_size": self.image_size,
                     "max_actions": self.max_actions, "allow_knock": self.allow_knock,
                     "action_cost": self.action_cost, "knock_cost": self.knock_cost,
                     "initial_rgb_path": self._initial_path})
        return self._observation(), self._public_info()

    def step(self, action):
        self._check_thread()
        if not self._has_episode:
            raise RuntimeError("Call reset before step")
        if not self._active:
            raise RuntimeError("Episode has ended; call reset before another action")
        valid = isinstance(action, str) and action in self._available_actions()
        self._num_actions += 1  # Invalid requests also consume the action budget.
        self._last_action = action if isinstance(action, str) and action in ACTIONS else None
        self._last_success = False
        self._last_error = None
        self._pre_action_rgb = self._rgb.copy()
        pre_path = self._image_path
        record = {"event": "action", "step": self._num_actions,
                  "action": action if isinstance(action, str) else repr(action),
                  "initial_rgb_path": self._initial_path, "pre_action_rgb_path": pre_path}
        reward = -self.action_cost
        if not valid:
            self._last_error = "invalid_action"
            record["error"] = "Action is unknown or disabled"
        else:
            if action == "knock":
                self._audio = None
                self._audio_status = "unavailable"
                self._pre_knock_rgb = self._pre_action_rgb.copy()
                self._pre_knock_path = pre_path
                reward -= self.knock_cost
            if action.startswith("sort_"):
                self._predicted_material = action[len("sort_"):]
            try:
                result = self._runner.run(action)
                record["skill_result"] = asdict(result)
                self._last_success = bool(result.success)
                if not result.success:
                    self._last_error = "skill_failure"
                if action == "knock" and result.success:
                    self._knock_count += 1  # Successful physical knocks, even if audio is unavailable.
                    raw_audio = result.info.get("audio", {})
                    record["audio"] = deepcopy(raw_audio)
                    try:
                        self._audio = self._safe_audio(raw_audio)
                    except (KeyError, TypeError, ValueError) as exc:
                        record["audio_error"] = str(exc)
                        self._audio = None
                    self._audio_status = "ok" if self._audio else "unavailable"
                    if self._audio:
                        # Identity stays private. Distinct files with identical waveforms
                        # are also duplicates when the sampler supplies their hash.
                        identity = (raw_audio.get("waveform_sha256") or
                                    raw_audio.get("clip_id") or raw_audio.get("audio_id"))
                        if not isinstance(identity, str) or not identity:
                            self._audio_status = "identity_unavailable"
                            self._audio = None
                        elif identity in self._seen_audio:
                            self._audio_status = "duplicate"
                            self._audio = None
                        else:
                            self._seen_audio.add(identity)
                    if self._audio and raw_audio.get("clip_id"):
                        record["audio_path"] = str(AUDIO_ROOT / "data" / "realimpact" / raw_audio["clip_id"])
                if action.startswith("sort_"):
                    self._physical_success = bool(result.success)
                    self._terminated = True  # A sorting decision ends the episode, even on failure.
                    self._reason = "sorted" if result.success else "sort_failed"
            except Exception as exc:
                record["exception"] = {"type": type(exc).__name__, "message": str(exc)}
                self._last_success = False
                self._last_error = "execution_error"
                if action.startswith("sort_"):
                    self._physical_success = False
                    self._terminated = True
                self._truncated = True
                self._reason = "execution_error"
            try:
                self._rgb = self._render()
                self._image_path = self._save_image(self._rgb, f"{self._num_actions:03d}_rgb.png")
            except Exception as exc:
                # Keep the previous image but make staleness explicit to the policy.
                record["observation_error"] = {"type": type(exc).__name__, "message": str(exc)}
                self._last_error = "observation_error"
                self._truncated = True
                self._reason = "observation_error"
        if not self._terminated and self._num_actions >= self.max_actions:
            self._truncated = True
            self._reason = self._reason or "action_limit"
        record.update({"success": self._last_success, "error_code": self._last_error,
                       "rgb_path": self._image_path, "pre_knock_rgb_path": self._pre_knock_path,
                       "knock_count": self._knock_count, "audio_status": self._audio_status,
                       "reward": reward, "terminated": self._terminated, "truncated": self._truncated})
        self._history.append(deepcopy(record))
        self._write(record)
        if self._terminated or self._truncated:
            self._finish()
        return self._observation(), reward, self._terminated, self._truncated, self._public_info()

    @staticmethod
    def _safe_audio(raw):
        if not isinstance(raw, dict):
            raise ValueError("Malformed audio result")
        if raw.get("status") != "ok":
            return None
        if not isinstance(raw.get("probabilities"), dict):
            raise ValueError("Audio probabilities must be a material dictionary")
        probabilities = {material: float(raw["probabilities"][material]) for material in MATERIALS}
        if (any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities.values())
                or not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-5)):
            raise ValueError("Invalid audio probability vector")
        entropy = -sum(p * math.log(p) for p in probabilities.values() if p > 0)
        return {"probabilities": probabilities, "confidence": max(probabilities.values()), "entropy": entropy}

    def _render(self):
        pixels = self._sim.sim.render(width=self.image_size, height=self.image_size,
                                      camera_name=self.camera)
        rgb = np.asarray(pixels)
        if rgb.shape != (self.image_size, self.image_size, 3) or rgb.dtype != np.uint8:
            raise ValueError("Renderer must return H×W×3 uint8 RGB")
        return rgb[::-1].copy()

    def _available_actions(self):
        if not self._active or self._terminated or self._truncated:
            return []
        # Knock and Sort call pick() internally, so all six skills can start from reset.
        return [a for a in ACTIONS if self.allow_knock or a != "knock"]

    def _observation(self):
        return {"rgb": self._rgb.copy(), "initial_rgb": self._initial_rgb.copy(),
                "pre_action_rgb": None if self._pre_action_rgb is None else self._pre_action_rgb.copy(),
                "pre_knock_rgb": None if self._pre_knock_rgb is None else self._pre_knock_rgb.copy(),
                "last_action": self._last_action, "last_action_success": self._last_success,
                "last_action_error": self._last_error,
                "audio_probabilities": None if self._audio is None else dict(self._audio["probabilities"]),
                "audio_confidence": None if self._audio is None else self._audio["confidence"],
                "audio_entropy": None if self._audio is None else self._audio["entropy"],
                "knock_count": self._knock_count, "step_count": self._num_actions,
                "available_actions": self._available_actions()}

    def _public_info(self):
        return {"error": self._last_error, "audio_status": self._audio_status,
                "termination_reason": self._reason,
                "rgb_is_current": self._last_error != "observation_error"}

    def get_episode_result(self):
        """Privileged evaluation only. Never pass this record to a policy."""
        if not self._has_episode:
            raise RuntimeError("No episode has been reset")
        return {"episode_id": self._episode_id, "seed": self._seed, "cup_id": self._cup_id,
                "true_material": self._material, "predicted_material": self._predicted_material,
                "classification_correct": (None if self._predicted_material is None else
                                           self._predicted_material == self._material),
                "physical_success": self._physical_success, "knock_count": self._knock_count,
                "num_actions": self._num_actions, "terminated": self._terminated,
                "truncated": self._truncated, "termination_reason": self._reason}

    def _save_image(self, rgb, name):
        if self.log_dir is None:
            return None
        from PIL import Image
        path = self.log_dir / self._episode_id / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(path)
        return str(path)

    def record_policy_event(self, event, data):
        """Append policy diagnostics to the existing private episode JSONL stream.

        This write-only hook exposes no evaluator state to the predictor. Policy
        summaries may be appended after the environment's terminal end record.
        """
        self._check_thread()
        if not self._has_episode:
            raise RuntimeError("Call reset before recording policy diagnostics")
        if event not in {"vlm_prediction", "vlm_knock", "vlm_summary", "vlm_error"}:
            raise ValueError("Unknown policy event")
        self._write({"event": event, "policy_data": deepcopy(data)})

    def _write(self, record):
        if self.log_dir is None:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with (self.log_dir / "episodes.jsonl").open("a") as stream:
            stream.write(json.dumps(self._log_value(
                {"episode_id": self._episode_id, "seed": self._seed, **record}), allow_nan=False) + "\n")

    @classmethod
    def _log_value(cls, value):
        """Keep diagnostics valid JSON even when a failed component returns NaN."""
        if isinstance(value, dict):
            return {str(k): cls._log_value(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [cls._log_value(v) for v in value]
        if isinstance(value, np.ndarray):
            return cls._log_value(value.tolist())
        if isinstance(value, np.generic):
            return cls._log_value(value.item())
        if isinstance(value, float) and not math.isfinite(value):
            return repr(value)
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return repr(value)

    def abort(self):
        """End an unfinished episode without inventing a sorting decision."""
        self._check_thread()
        if not self._has_episode:
            raise RuntimeError("No episode has been reset")
        if self._active:
            self._truncated = True
            self._reason = "aborted"
            self._finish()
        return self.get_episode_result()

    def _finish(self):
        if self._active:
            self._active = False
            self._write({"event": "end", **self.get_episode_result()})

    def close(self):
        if self._closed:
            return
        self._check_thread()
        try:
            if self._active:
                self._truncated = True
                self._reason = "closed"
                self._finish()
        finally:
            if self._sim is not None:
                self._sim.close()
                self._sim = None
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

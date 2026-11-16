"""Iterative policy using only public observations for material decisions."""
from copy import deepcopy
import math

from .predictor import entropy, probabilities


def run_episode(env, predictor, *, seed=42, cup_id=None, policy="uncertainty",
                entropy_threshold=1.0, max_knocks_per_object=3):
    """Run one episode; evaluator results are read only after action selection.

    The knock budget caps attempts (including failed attempts); the environment
    separately counts successful physical knocks. Reserve one action for Sort.
    Failed skills or unavailable/unidentifiable audio stop probing and retain the
    latest VLM prediction. Duplicate audio is skipped and may be retried within
    the remaining budget. Terminal/truncated episodes receive no further actions.
    """
    if policy not in {"never_knock", "uncertainty"}:
        raise ValueError("Unknown policy")
    if not math.isfinite(entropy_threshold) or not 0 <= entropy_threshold <= math.log(4):
        raise ValueError("entropy_threshold must be between 0 and ln(4), in nats")
    if type(max_knocks_per_object) is not int or max_knocks_per_object < 0:
        raise ValueError("max_knocks_per_object must be a nonnegative integer")
    obs, info = env.reset(seed=seed, cup_id=cup_id)
    image = obs["initial_rgb"].copy()
    history, predictions, knocks = [], [], []
    attempts = 0
    terminated = truncated = False
    stop_reason = None
    latest = None

    def predict():
        # Copies prevent predictor mutation of the original image/history.
        probs = probabilities(predictor.predict_proba(
            image.copy(), audio_history=deepcopy(history) if history else None))
        record = {"phase": "audio_conditioned" if history else "vision_only",
                  "after_knock_attempt": attempts, "audio_history": deepcopy(history),
                  "probabilities": probs, "entropy": entropy(probs)}
        predictions.append(record)
        env.record_policy_event("vlm_prediction", record)
        return probs

    try:
        latest = predict()
        while policy == "uncertainty" and entropy(latest) >= entropy_threshold:
            if attempts >= max_knocks_per_object:
                stop_reason = "knock_budget"
                break
            if env.max_actions - obs["step_count"] <= 1:
                stop_reason = "action_budget"
                break
            if "knock" not in obs["available_actions"]:
                stop_reason = "knock_disabled"
                break
            attempts += 1
            obs, _, terminated, truncated, info = env.step("knock")
            audio = obs["audio_probabilities"]
            accepted = bool(obs["last_action_success"] and info["audio_status"] == "ok"
                            and audio is not None)
            if accepted:
                history.append(probabilities(audio))
                # Initial RGB is retained even when the skill changes the view.
                latest = predict()
            record = {"attempt": attempts, "successful_knocks": obs["knock_count"],
                      "skill_success": obs["last_action_success"],
                      "audio_status": info["audio_status"], "audio_probabilities": audio,
                      "evidence_accepted": accepted, "probabilities": latest,
                      "entropy": entropy(latest), "prediction_updated": accepted}
            knocks.append(record)
            env.record_policy_event("vlm_knock", record)
            if terminated or truncated:
                stop_reason = "episode_ended"
                break
            if not obs["last_action_success"]:
                stop_reason = "knock_failed"
                break
            if not accepted and info["audio_status"] != "duplicate":
                stop_reason = "audio_unavailable"
                break

        if stop_reason is None:
            stop_reason = "never_knock" if policy == "never_knock" else "low_uncertainty"
        final_material = max(latest, key=latest.get)
        if not terminated and not truncated:
            obs, _, terminated, truncated, info = env.step("sort_" + final_material)
        result = env.get_episode_result()  # Evaluation only, never sent to predictor.
        summary = {
            "policy": policy, "predictor": deepcopy(getattr(predictor, "metadata", {})),
            "entropy_threshold": entropy_threshold, "max_knocks_per_object": max_knocks_per_object,
            "initial_prediction": predictions[0], "predictions": predictions,
            "knocks": knocks, "audio_history": history, "knock_attempts": attempts,
            "knock_count": obs["knock_count"], "final_probabilities": latest,
            "final_entropy": entropy(latest), "final_vlm_material": final_material,
            "knock_budget_exhausted": (policy == "uncertainty" and attempts >= max_knocks_per_object),
            "forced_by_knock_budget": stop_reason == "knock_budget",
            "stop_reason": stop_reason, "result": result,
            "pipeline_complete": bool(terminated and not truncated and result["physical_success"]),
        }
        env.record_policy_event("vlm_summary", summary)
        return summary
    except Exception as exc:
        # Model errors must never silently become mock predictions or audio decisions.
        env.record_policy_event("vlm_error", {"exception": type(exc).__name__,
                                              "message": str(exc), "knock_attempts": attempts})
        env.abort()
        raise

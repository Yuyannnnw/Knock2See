"""Run complete scripted material-sorting episodes without a VLM.

From simulation/: python -m knock2see_sim.demo_episode --all-materials
Only the observation's audio probabilities choose the sorting action. Ground truth
is accessed afterwards for evaluation and is never used by the scripted policy.
"""
import argparse
import json
import os
from pathlib import Path


def run_episode(env, *, seed, cup_id=None):
    obs, info = env.reset(seed=seed, cup_id=cup_id)
    if obs["audio_probabilities"] is not None:
        raise AssertionError("Reset exposed stale audio")
    print(f"RESET: RGB {obs['rgb'].shape}, audio=None", flush=True)
    for action in ("pick", "knock"):
        obs, _, terminated, truncated, info = env.step(action)
        print(f"{action.upper()}: success={obs['last_action_success']} audio={info['audio_status']}", flush=True)
        if not obs["last_action_success"] or terminated or truncated:
            return {"pipeline_complete": False, "result": env.abort()}
    probs = obs["audio_probabilities"]
    if probs is None:
        return {"pipeline_complete": False, "result": env.abort()}
    predicted = max(probs, key=probs.get)
    obs, _, terminated, truncated, _ = env.step(f"sort_{predicted}")
    print(f"SORT: target={predicted} success={obs['last_action_success']}", flush=True)
    return {"pipeline_complete": bool(terminated and not truncated and obs['last_action_success']),
            "result": env.get_episode_result()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--cup-id", help="e.g. browser:cup_0004")
    select.add_argument("--all-materials", action="store_true", help="one generated cup per material")
    select.add_argument("--cup-ids", nargs="+", help="run an explicit sequence of private catalog IDs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--camera", choices=("overview", "agentview", "robot0_eye_in_hand"), default="overview")
    parser.add_argument("--max-actions", type=int, default=6)
    parser.add_argument("--log-dir", type=Path, default=Path("artifacts/episodes"))
    parser.add_argument("--gl", choices=("egl", "osmesa"), default="egl")
    args = parser.parse_args()
    os.environ["MUJOCO_GL"] = args.gl
    from .episode import Knock2SeeEnv
    cups = ([f"browser:cup_{i:04d}" for i in (0, 3, 6, 9)] if args.all_materials
            else args.cup_ids or [args.cup_id])
    results = []
    with Knock2SeeEnv(image_size=args.size, camera=args.camera, max_actions=args.max_actions,
                     log_dir=args.log_dir) as env:
        for index, cup in enumerate(cups):
            result = run_episode(env, seed=args.seed + index, cup_id=cup)
            results.append(result)
            print(json.dumps(result), flush=True)
    print(f"Private evaluation logs: {args.log_dir.resolve() / 'episodes.jsonl'}", flush=True)
    # Teacher classification errors are valid research outcomes, not integration failures.
    if not all(r["pipeline_complete"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

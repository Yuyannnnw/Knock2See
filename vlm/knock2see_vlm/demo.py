"""Run frozen VLM-controlled episodes; --mock is explicitly synthetic."""
import argparse
import json
import os
from pathlib import Path

from .policy import run_episode
from .predictor import MockPredictor, QwenMaterialPredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--cup-id")
    select.add_argument("--cup-ids", nargs="+")
    select.add_argument("--all-materials", action="store_true")
    parser.add_argument("--mock", action="store_true", help="synthetic predictor; NOT real VLM inference")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:0")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--policy", choices=("never_knock", "uncertainty"), default="uncertainty")
    parser.add_argument("--entropy-threshold", type=float, default=1.0)
    parser.add_argument("--max-knocks-per-object", type=int, default=3)
    parser.add_argument("--max-actions", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--camera", choices=("overview", "agentview", "robot0_eye_in_hand"),
                        default="robot0_eye_in_hand", help="VLM RGB camera (default: wrist camera)")
    parser.add_argument("--log-dir", type=Path, default=Path("simulation/artifacts/vlm_episodes"))
    parser.add_argument("--gl", choices=("egl", "osmesa"), default="egl")
    args = parser.parse_args()
    os.environ["MUJOCO_GL"] = args.gl
    from knock2see_sim import Knock2SeeEnv
    if args.mock:
        print("MOCK PREDICTOR: integration demonstration only; real VLM inference is NOT verified.", flush=True)
        predictor = MockPredictor()
    else:
        predictor = QwenMaterialPredictor(args.model, device=args.device,
                                         temperature=args.temperature, camera=args.camera,
                                         local_files_only=args.local_files_only)
    cups = ([f"browser:cup_{i:04d}" for i in (0, 3, 6, 9)] if args.all_materials
            else args.cup_ids or [args.cup_id])
    results = []
    with Knock2SeeEnv(image_size=args.size, camera=args.camera, max_actions=args.max_actions,
                     allow_knock=args.policy != "never_knock", log_dir=args.log_dir) as env:
        for index, cup in enumerate(cups):
            result = run_episode(env, predictor, seed=args.seed + index, cup_id=cup,
                                 policy=args.policy, entropy_threshold=args.entropy_threshold,
                                 max_knocks_per_object=args.max_knocks_per_object)
            results.append(result)
            print(json.dumps(result), flush=True)
    if not all(r["pipeline_complete"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

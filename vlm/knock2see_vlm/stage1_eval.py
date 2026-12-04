"""Stage 1 evaluation on a rendered cup dataset: the frozen VLM with audio in its prompt.

For every cup of one split and cue strength (``dataset.py``), the frozen
``QwenMaterialPredictor`` scores the cup's wrist image (the episode's ``initial_rgb``), then
re-scores the same image after 1..K knocks with the full chronological audio history in the
prompt, as ``policy.py`` does. Knock audio comes from ``teacher.py``: distinct recordings of
the cup's material, held-out ``valid``/``test`` clips by default. Audio depends only on the
material, so no physics runs (the same fast loop as Stage 2). Results are classification
only; physical sorting is not simulated. ``--view crop`` scores the fixed crop around the spawn
point that ``features.py`` and ``lora.py`` use (default: the full image, as the episode policy).

Each cup and seed has one trajectory p_0..p_K. Every stopping rule reads it:

- ``never``: p_0, the zero-shot baseline (identical across seeds);
- ``always_k``: p_k, a fixed k knocks (k = 1..K);
- ``uncertainty_<tau>``: knock while entropy(p_k) >= tau, at most K knocks (``policy.py``).

Three arms combine the same evidence, using the VLM arm's knock decisions so that all
arms see identical audio: ``vlm`` (the Stage 1 re-scoring), ``product`` (normalized
p_0 * mean audio, ``learning.fuse``) and ``audio`` (mean audio alone; p_0 with no knock).
``product`` and ``audio`` are references that need no further model call.

Ground truth chooses the audio pool and scores results; it never enters a prompt. Scores
are relative candidate scores (``predictor.py``), not calibrated probabilities.

    python -m knock2see_vlm.stage1_eval --dataset $D --cue-strength 1.0 \\
        --max-knocks 3 --taus 0.3 0.5 0.8 1.0 --seeds 0 1 2 --local-files-only --out s1.json
"""
import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np

from .dataset import cup_dir
from .features import CROP_BOX, views
from .learning import CONFIDENT, entropy, fuse
from .predictor import MATERIALS, build_prompt

ARMS = ("vlm", "product", "audio")
HEADLINE = ("accuracy", "mean_knocks", "confident_error", "fixed", "broken")


def rule_names(max_knocks, taus):
    names = ["never"] + [f"always_{k}" for k in range(1, max_knocks + 1)]
    return names + [f"uncertainty_{float(tau)!r}" for tau in taus]  # repr round-trips exactly


def knocks_used(vlm_entropies, rule, max_knocks):
    """Knocks a rule spends on one trajectory (entropies of p_0..p_K)."""
    if rule == "never":
        return 0
    kind, value = rule.split("_", 1)
    if kind == "always":
        return min(int(value), max_knocks)
    if kind != "uncertainty":
        raise ValueError(f"Unknown rule {rule}")
    tau = float(value)
    for k in range(max_knocks + 1):
        if vlm_entropies[k] < tau:  # policy.py knocks while entropy >= tau
            return k
    return max_knocks


def arm_probabilities(arm, P, A, k):
    """Final probabilities of an arm after k knocks (P: (K+1) x 4 VLM scores, A: K x 4 audio)."""
    if arm == "vlm":
        return P[k]
    if k == 0:
        return P[0]
    mean = A[:k].mean(0)
    if arm == "product":
        return fuse(P[0], mean)
    if arm == "audio":
        return mean / mean.sum()
    raise ValueError(f"Unknown arm {arm}")


def trajectory(predictor, image, material, teacher, max_knocks, p0):
    """VLM scores p_0..p_K after 0..K distinct knocks, the audio probabilities, and clip ids."""
    P, A, ids, history = [np.asarray(p0, dtype=np.float64)], [], [], []
    for _ in range(max_knocks):
        p_a, audio_id = teacher.knock(material, exclude=ids)
        p_a = np.asarray(p_a, dtype=np.float64)
        p_a = p_a / p_a.sum()
        ids.append(audio_id)
        A.append(p_a)
        history.append({m: float(v) for m, v in zip(MATERIALS, p_a)})
        scores = predictor.predict_proba(image, audio_history=[dict(h) for h in history])
        P.append(np.array([scores[m] for m in MATERIALS], dtype=np.float64))
    return np.array(P), np.array(A).reshape(-1, len(MATERIALS)), ids


def metrics(final, initial, y, knocks):
    """Classification metrics of final probabilities against labels, relative to p_0."""
    final, initial = np.asarray(final, dtype=np.float64), np.asarray(initial, dtype=np.float64)
    y, knocks = np.asarray(y), np.asarray(knocks)
    predicted, before = final.argmax(1), initial.argmax(1)
    confusion = np.zeros((len(MATERIALS), len(MATERIALS)), dtype=int)
    np.add.at(confusion, (y, predicted), 1)
    return {"n": int(len(y)),
            "accuracy": float((predicted == y).mean()),
            "per_class_accuracy": {m: float((predicted[y == k] == k).mean())
                                   for k, m in enumerate(MATERIALS) if (y == k).any()},
            "confident_error": float(((predicted != y) & (final.max(1) >= CONFIDENT)).mean()),
            "mean_entropy": float(entropy(final).mean()),
            "mean_knocks": float(knocks.mean()),
            "knock_rate": float((knocks > 0).mean()),
            "changed": float((predicted != before).mean()),
            "fixed": float(((before != y) & (predicted == y)).mean()),
            "broken": float(((before == y) & (predicted != y)).mean()),
            "confusion_true_by_predicted": confusion.tolist()}


def score_runs(trajectories, y, rules, max_knocks):
    """Metrics for every arm and rule from a list of (P, A) trajectories in label order."""
    P0 = np.array([P[0] for P, _ in trajectories])
    out = {}
    for arm in ARMS:
        out[arm] = {}
        for rule in rules:
            used = [knocks_used(entropy(P), rule, max_knocks) for P, _ in trajectories]
            final = [arm_probabilities(arm, P, A, k) for (P, A), k in zip(trajectories, used)]
            out[arm][rule] = metrics(final, P0, y, used)
    return out


def summarize(per_seed):
    """Mean and standard deviation over seeds of the headline metrics."""
    first = per_seed[0]
    summary = {}
    for arm, rules in first.items():
        summary[arm] = {}
        for rule in rules:
            summary[arm][rule] = {}
            for key in HEADLINE:
                values = np.array([run[arm][rule][key] for run in per_seed])
                summary[arm][rule][key] = {"mean": float(values.mean()),
                                           "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0}
    return summary


def evaluate(predictor, teacher, images, labels, keys, max_knocks, taus, seeds,
             trajectory_log=None, progress_every=25):
    """Run every cup for every seed; returns per-seed metrics and their summary.

    ``teacher`` must provide ``knock(material, exclude)`` and a replaceable ``rng``; it is
    reseeded per (seed, cup) so a cup's audio draws do not depend on cup order.
    """
    if max_knocks < 0 or any(not 0 <= t <= math.log(len(MATERIALS)) for t in taus):
        raise ValueError("max_knocks must be >= 0 and every tau in [0, ln 4] nats")
    if not (len(images) == len(labels) == len(keys)) or not len(images):
        raise ValueError("Need aligned, nonempty images, labels and keys")
    y = np.asarray(labels, dtype=int)
    rules = rule_names(max_knocks, taus)
    started = time.time()
    p0 = []
    for i, image in enumerate(images):  # vision-only scores do not depend on the seed
        scores = predictor.predict_proba(image)
        p0.append([scores[m] for m in MATERIALS])
        if progress_every and (i + 1) % progress_every == 0:
            print(f"vision-only {i + 1}/{len(images)}  {time.time() - started:.0f} s", flush=True)
    per_seed = []
    for seed in seeds:
        runs = []
        for i, (image, label, key) in enumerate(zip(images, y, keys)):
            teacher.rng = np.random.default_rng([seed, i, 11])
            P, A, ids = trajectory(predictor, image, MATERIALS[label], teacher, max_knocks, p0[i])
            runs.append((P, A))
            if trajectory_log is not None:
                trajectory_log.write(json.dumps({
                    "seed": seed, "key": key, "material": MATERIALS[label],
                    "vlm": P.tolist(), "vlm_entropy": entropy(P).tolist(),
                    "audio": A.tolist(), "audio_ids": ids}) + "\n")
            if progress_every and (i + 1) % progress_every == 0:
                print(f"seed {seed}: {i + 1}/{len(images)} cups  {time.time() - started:.0f} s", flush=True)
        per_seed.append(score_runs(runs, y, rules, max_knocks))
    return {"rules": rules, "per_seed": per_seed, "summary": summarize(per_seed),
            "seconds": round(time.time() - started, 1)}


def load_records(dataset, cue_strength, split, limit=None):
    """Manifest records of one cue strength and split, by index (materials interleave)."""
    lines = (Path(dataset) / "manifest.jsonl").read_text().splitlines()
    records = sorted((json.loads(line) for line in lines if line.strip()),
                     key=lambda r: (r["cue_strength"], r["split"], r["index"]))
    rows = [r for r in records
            if math.isclose(r["cue_strength"], cue_strength, abs_tol=1e-6) and r["split"] == split]
    if limit:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"No {split} records with cue strength {cue_strength}")
    return rows


def image_path(dataset, record):
    """The rgb.png inside this dataset folder, else the absolute path from the manifest."""
    local = cup_dir(dataset, record["cue_strength"], record["split"], record["index"]) / "rgb.png"
    return local if local.is_file() else Path(record["image"])


def load_images(dataset, records, view="full"):
    """RGB images of the records in the chosen view: ``full`` or ``crop`` (``features.views``)."""
    from PIL import Image
    if view not in ("full", "crop"):
        raise ValueError("view must be full or crop")
    return [views(Image.open(image_path(dataset, r)).convert("RGB"))[view] for r in records]


def repo_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, cwd=Path(__file__).resolve().parent, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def print_table(result):
    """Accuracy per rule (rows) and arm (columns). An arm that needs audio prints x when the
    rule knocked no cup in any seed; where only some cups were knocked, unknocked cups use p_0."""
    summary = result["summary"]
    print(f"\n{'rule':28s} " + " ".join(f"{arm:>16s}" for arm in ARMS) + f" {'knocks':>7s}")
    for rule in result["rules"]:
        knocks = summary["vlm"][rule]["mean_knocks"]["mean"]
        cells = []
        for arm in ARMS:
            s = summary[arm][rule]["accuracy"]
            cells.append(f"{'x':>16s}" if arm != "vlm" and knocks == 0
                         else f"{s['mean']:7.3f} +- {s['std']:5.3f}")
        print(f"{rule:28s} " + " ".join(cells) + f" {knocks:7.2f}")
    print("x: no knock, no audio. Rows with some knocks: unknocked cups use the vision-only "
          "prediction in every arm.\nFull metrics (per-class accuracy, confident errors, "
          "fixed/broken, confusion matrices) are in the JSON.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True, help="dataset.py output (manifest.jsonl)")
    parser.add_argument("--cue-strength", type=float, required=True)
    parser.add_argument("--split", default="test", choices=("test", "stream"))
    parser.add_argument("--view", default="full", choices=("full", "crop"),
                        help="full wrist image (episode policy) or the fixed crop used by lora.py")
    parser.add_argument("--limit", type=int, help="first N cups only (N divisible by 4 keeps materials balanced)")
    parser.add_argument("--max-knocks", type=int, default=3)
    parser.add_argument("--taus", type=float, nargs="*", default=[0.3, 0.5, 0.8, 1.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--teacher-splits", nargs="+", default=["test"],
                        help="RealImpact splits to draw knocks from (default: test objects only)")
    parser.add_argument("--allow-teacher-training-clips", action="store_true",
                        help="permit the train split (training-inclusive ablation only)")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--answer-prefix", default="Material:",
                        help='start the answer with this text and score " <label>", one token per label '
                             '(default "Material:"; pass "" for bare labels, as before 2026-12-04)')
    parser.add_argument("--out", type=Path, required=True, help="result JSON; trajectories go next to it")
    args = parser.parse_args()

    from .predictor import QwenMaterialPredictor
    from .teacher import HeldOutTeacher

    records = load_records(args.dataset, args.cue_strength, args.split, args.limit)
    images = load_images(args.dataset, records, args.view)
    labels = [MATERIALS.index(r["material"]) for r in records]
    keys = [r["key"] for r in records]
    teacher = HeldOutTeacher(args.teacher_splits, seed=0,
                             allow_training_clips=args.allow_teacher_training_clips)
    camera = records[0].get("camera")
    predictor = QwenMaterialPredictor(args.model, device=args.device, temperature=args.temperature,
                                      local_files_only=args.local_files_only, camera=camera,
                                      answer_prefix=args.answer_prefix or None)
    manifest = Path(args.dataset) / "manifest.jsonl"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    trajectories = args.out.with_suffix(".trajectories.jsonl")
    with trajectories.open("w") as log:
        result = evaluate(predictor, teacher, images, labels, keys, args.max_knocks, args.taus,
                          args.seeds, trajectory_log=log)
    import torch
    import transformers
    config = predictor.model.config
    result.update({
        "dataset": str(args.dataset), "cue_strength": args.cue_strength, "split": args.split,
        "view": args.view, "crop_box": list(CROP_BOX) if args.view == "crop" else None,
        "cups": len(records), "cups_per_material": {m: labels.count(k) for k, m in enumerate(MATERIALS)},
        "max_knocks": args.max_knocks, "taus": args.taus, "seeds": args.seeds,
        "teacher_splits": args.teacher_splits,
        "teacher_training_clips_allowed": args.allow_teacher_training_clips,
        "teacher_accuracy": teacher.accuracy(),
        "trajectories": str(trajectories),
        "provenance": {"predictor": predictor.metadata,
                       "model_commit": getattr(config, "_commit_hash", None),
                       "torch": torch.__version__, "transformers": transformers.__version__,
                       "repo_commit": repo_commit(),
                       "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                       "camera": camera, "size": records[0].get("size"),
                       "answer_prefix": args.answer_prefix or None,
                       "prompt_vision_only": build_prompt(camera=camera),
                       "prompt_with_audio_example": build_prompt([dict.fromkeys(MATERIALS, 0.25)], camera=camera)}})
    with args.out.open("w") as stream:
        json.dump(result, stream, indent=1, allow_nan=False)
    print_table(result)
    print(f"\n{len(records)} cups x {len(args.seeds)} seeds in {result['seconds']} s -> {args.out}")


if __name__ == "__main__":
    main()

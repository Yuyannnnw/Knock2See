"""Vision-only material scores of the frozen VLM, raw and with label-prior corrections.

Each test cup is scored from its image alone (no audio), as the ``never`` rule of
``stage1_eval.py``. Raw accuracy cannot tell "does not see the material" from "prefers one
label word", so two corrections are reported next to it; each divides the four scores by a
prior and renormalizes:

- ``content_free``: the prior is the mean score of content-free images (uniform gray, black
  and white, same size as the cups), as in contextual calibration (Zhao et al., 2021);
- ``batch``: the prior is the mean score over the evaluated cups. It uses no labels, but it
  uses the test batch; with balanced materials it removes any constant label preference.

If a correction lifts accuracy well above chance, the image carries material information the
raw argmax hides; if every variant stays near 0.25, the model does not separate the materials.
Cue strength 0.0 is the control: materials look the same on average there, so every variant
should stay near chance.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from .predictor import MATERIALS, build_prompt
from .stage1_eval import load_images, load_records, repo_commit

VARIANTS = ("raw", "content_free", "batch")


def correct(P, prior):
    """Divide each row of P by the prior and renormalize."""
    P, prior = np.asarray(P, dtype=np.float64), np.asarray(prior, dtype=np.float64)
    if prior.shape != (len(MATERIALS),) or not np.all(prior > 0):
        raise ValueError("prior must hold one positive score per material")
    Q = P / prior
    return Q / Q.sum(1, keepdims=True)


def metrics(P, y):
    """Accuracy, per-class accuracy and confusion matrix (rows: truth, columns: prediction)."""
    P, y = np.asarray(P, dtype=np.float64), np.asarray(y, dtype=int)
    predicted = P.argmax(1)
    confusion = np.zeros((len(MATERIALS), len(MATERIALS)), dtype=int)
    np.add.at(confusion, (y, predicted), 1)
    return {"accuracy": float((predicted == y).mean()),
            "per_class_accuracy": {m: float((predicted[y == k] == k).mean())
                                   for k, m in enumerate(MATERIALS) if (y == k).any()},
            "confusion": confusion.tolist(),
            "predicted_counts": dict(zip(MATERIALS, np.bincount(predicted, minlength=len(MATERIALS)).tolist()))}


def content_free_images(size):
    from PIL import Image
    return [Image.new("RGB", size, (v, v, v)) for v in (128, 0, 255)]


def score(predictor, images, progress_every=0, label=""):
    started, rows = time.time(), []
    for i, image in enumerate(images):
        scores = predictor.predict_proba(image)
        rows.append([scores[m] for m in MATERIALS])
        if progress_every and (i + 1) % progress_every == 0:
            print(f"{label} {i + 1}/{len(images)}  {time.time() - started:.0f} s", flush=True)
    return np.asarray(rows, dtype=np.float64)


def evaluate(P, y, content_free_prior):
    """Metrics of the raw scores and of both corrections."""
    P = np.asarray(P, dtype=np.float64)
    variants = {"raw": P, "content_free": correct(P, content_free_prior), "batch": correct(P, P.mean(0))}
    return {name: metrics(Q, y) for name, Q in variants.items()}, P.mean(0).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--cue-strengths", type=float, nargs="+", default=[1.0, 0.0])
    parser.add_argument("--split", default="test", choices=("test", "stream"))
    parser.add_argument("--view", default="full", choices=("full", "crop"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct", help="hub id or local directory")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--answer-prefix", default="Material:",
                        help='start the answer with this text and score " <label>", one token per label '
                             '(default "Material:"; pass "" for bare labels)')
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import torch
    import transformers
    from .predictor import QwenMaterialPredictor

    data = {cue: load_records(args.dataset, cue, args.split, args.limit) for cue in args.cue_strengths}
    first = next(iter(data.values()))[0]
    camera = first.get("camera")
    predictor = QwenMaterialPredictor(args.model, device=args.device, temperature=args.temperature,
                                      local_files_only=args.local_files_only, camera=camera,
                                      answer_prefix=args.answer_prefix or None)
    size = load_images(args.dataset, [first], args.view)[0].size
    free = score(predictor, content_free_images(size))
    prior = free.mean(0)
    print("content-free scores", dict(zip(MATERIALS, prior.round(3).tolist())), flush=True)

    result = {"model": args.model, "answer_prefix": args.answer_prefix or None,
              "dataset": str(args.dataset), "split": args.split, "view": args.view,
              "camera": camera, "prompt": build_prompt(camera=camera), "materials": list(MATERIALS),
              "content_free_scores": {"images": ["gray128", "black", "white"], "scores": free.tolist(),
                                      "prior": prior.tolist()},
              "provenance": {"repo_commit": repo_commit(), "torch": torch.__version__,
                             "transformers": transformers.__version__},
              "cues": {}}
    started = time.time()
    for cue, records in data.items():
        y = np.array([MATERIALS.index(r["material"]) for r in records])
        P = score(predictor, load_images(args.dataset, records, args.view), 50, f"cue {cue:.2f}")
        variants, batch_prior = evaluate(P, y, prior)
        result["cues"][f"{cue:.2f}"] = {"cups": len(records), "variants": variants, "batch_prior": batch_prior,
                                        "keys": [r["key"] for r in records], "labels": y.tolist(),
                                        "scores": P.round(6).tolist()}
        print(f"cue {cue:.2f}: " + "  ".join(f"{v} {variants[v]['accuracy']:.3f}" for v in VARIANTS)
              + f"  predicted (raw) {variants['raw']['predicted_counts']}", flush=True)
    result["seconds"] = round(time.time() - started, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

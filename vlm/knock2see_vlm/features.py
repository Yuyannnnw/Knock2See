"""Frozen Qwen3-VL zero-shot scores and hidden-state features for a rendered cup dataset.

For every image in ``manifest.jsonl`` this stores, in one ``features.npz``:

- ``zero_shot``: the existing ``QwenMaterialPredictor`` vision-only scores (full image).
- ``<view>_last``: the language backbone's normalized final state (the input of the LM head)
  at the last prompt token, i.e. the model's state just before it would answer the
  material question (the proposal's "representation").
- ``<view>_image``: the same normalized final states averaged over the image-token
  positions. These are decoder states, not raw vision-encoder features; with causal
  attention they cannot see the question text that follows the image.

Views: ``full`` (the episode image) and ``crop`` (a fixed box around the spawn point,
resized back to the image size). The wrist camera is fixed at the home pose and every cup
spawns at the same place, so the box uses no privileged information.
Ground-truth material is copied from the manifest for evaluation only.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .predictor import MATERIALS, QwenMaterialPredictor, build_prompt

CROP_BOX = (48, 32, 208, 192)  # left, upper, right, lower in a 256 x 256 wrist image
FEATURE_DEFINITION = ("Qwen3VLModel.last_hidden_state (after the final text RMSNorm); "
                      "_last = last prompt token, _image = mean over image_token_id positions")


def views(image, crop_box=CROP_BOX):
    width, height = image.size
    scale_x, scale_y = width / 256, height / 256
    box = (round(crop_box[0] * scale_x), round(crop_box[1] * scale_y),
           round(crop_box[2] * scale_x), round(crop_box[3] * scale_y))
    return {"full": image, "crop": image.crop(box).resize(image.size, Image.BICUBIC)}


def hidden_features(predictor, image):
    """(last-prompt-token state, mean image-token state) from the normalized final layer."""
    import torch
    processor, model = predictor.processor, predictor.model
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": build_prompt()}]}]
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prefix], images=[image], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        # The backbone's last_hidden_state is normalized; the outer model's hidden_states[-1]
        # is not, and the outer call would also compute unused vocabulary logits.
        output = model.model(**inputs, use_cache=False, output_hidden_states=False,
                             return_dict=True)
    states = output.last_hidden_state[0].float()
    image_mask = inputs["input_ids"][0].to(states.device) == model.config.image_token_id
    if not bool(image_mask.any()):
        raise ValueError("No image tokens found in the prompt")
    # copy(): on CPU, .cpu() is a no-op and a bare view would keep the whole sequence alive.
    return states[-1].cpu().numpy().copy(), states[image_mask].mean(0).cpu().numpy()


def provenance(predictor, manifest):
    import torch
    import transformers
    config = predictor.model.config
    return {"predictor": predictor.metadata, "classes": list(MATERIALS),
            "model_name_or_path": getattr(config, "_name_or_path", None),
            "model_commit": getattr(config, "_commit_hash", None),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "manifest_sha256": hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
            "feature_definition": FEATURE_DEFINITION, "crop_box": list(CROP_BOX),
            "prompt": build_prompt()}


def extract(dataset, out, model="Qwen/Qwen3-VL-2B-Instruct", device="auto",
            local_files_only=False, limit=None):
    manifest = Path(dataset) / "manifest.jsonl"
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    records = records[:limit] if limit else records
    predictor = QwenMaterialPredictor(model, device=device, local_files_only=local_files_only)
    arrays = {"zero_shot": []}
    for k, record in enumerate(records):
        image = Image.open(record["image"]).convert("RGB")
        scores = predictor.predict_proba(image)
        arrays["zero_shot"].append([scores[m] for m in MATERIALS])
        for name, view in views(image).items():
            last, mean_image = hidden_features(predictor, view)
            arrays.setdefault(f"{name}_last", []).append(last)
            arrays.setdefault(f"{name}_image", []).append(mean_image)
        if k % 100 == 0:
            print(f"{k}/{len(records)}", flush=True)
    meta = {"key": [r["key"] for r in records],
            "cue_strength": [r["cue_strength"] for r in records],
            "split": [r["split"] for r in records],
            "label": [MATERIALS.index(r["material"]) for r in records]}
    np.savez(out, **{k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()},
             **{k: np.asarray(v) for k, v in meta.items()},
             provenance=json.dumps(provenance(predictor, manifest)))
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--limit", type=int, help="only the first N records (smoke test)")
    args = parser.parse_args()
    count = extract(args.dataset, args.out, args.model, args.device, args.local_files_only, args.limit)
    print(f"wrote {count} records -> {args.out}")


if __name__ == "__main__":
    main()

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
import sys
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


def provenance(predictor, manifest_bytes):
    import torch
    import transformers
    config = predictor.model.config
    return {"predictor": predictor.metadata, "classes": list(MATERIALS),
            "model_name_or_path": getattr(config, "_name_or_path", None),
            "model_commit": getattr(config, "_commit_hash", None),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "feature_definition": FEATURE_DEFINITION, "crop_box": list(CROP_BOX),
            "prompt": build_prompt()}


FEATURE_ARRAYS = ("zero_shot", "full_last", "full_image", "crop_last", "crop_image")
META_ARRAYS = ("key", "cue_strength", "split", "label", "manifest_index")


def shard_positions(count, shard=0, num_shards=1):
    """Manifest positions handled by one shard: every num_shards-th record."""
    if (type(num_shards) is not int or type(shard) is not int
            or num_shards < 1 or not 0 <= shard < num_shards):
        raise ValueError("need integers with 0 <= shard < num_shards")
    return list(range(shard, count, num_shards))


def extract(dataset, out, model="Qwen/Qwen3-VL-2B-Instruct", device="auto",
            local_files_only=False, limit=None, shard=0, num_shards=1):
    """Features for one shard of the manifest (all records by default).

    ``manifest_index`` records each row's manifest position, so ``merge_shards`` can
    reassemble shards in manifest order and check coverage.
    """
    # Read the manifest once, so the hash in provenance matches the records actually used.
    manifest_bytes = (Path(dataset) / "manifest.jsonl").read_bytes()
    records = [json.loads(line) for line in manifest_bytes.decode("utf-8").splitlines()]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        records = records[:limit]
    positions = shard_positions(len(records), shard, num_shards)
    if len(records) < num_shards:  # an empty shard could not be merged
        raise ValueError("num_shards must not exceed the records selected after --limit")
    predictor = QwenMaterialPredictor(model, device=device, local_files_only=local_files_only)
    arrays = {"zero_shot": []}
    for k, position in enumerate(positions):
        record = records[position]
        image = Image.open(record["image"]).convert("RGB")
        scores = predictor.predict_proba(image)
        arrays["zero_shot"].append([scores[m] for m in MATERIALS])
        for name, view in views(image).items():
            last, mean_image = hidden_features(predictor, view)
            arrays.setdefault(f"{name}_last", []).append(last)
            arrays.setdefault(f"{name}_image", []).append(mean_image)
        if k % 100 == 0:
            print(f"{k}/{len(positions)}", flush=True)
    chosen = [records[p] for p in positions]
    meta = {"key": [r["key"] for r in chosen],
            "cue_strength": [r["cue_strength"] for r in chosen],
            "split": [r["split"] for r in chosen],
            "label": [MATERIALS.index(r["material"]) for r in chosen],
            "manifest_index": positions}
    info = provenance(predictor, manifest_bytes)
    info.update({"shard": shard, "num_shards": num_shards, "manifest_records": len(records)})
    np.savez(out, **{k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()},
             **{k: np.asarray(v) for k, v in meta.items()}, provenance=json.dumps(info))
    return len(positions)


def check_shards(shards, infos):
    """Each shard has every array, aligned rows, its exact positions and float32 features."""
    hidden_widths = set()
    required = FEATURE_ARRAYS + META_ARRAYS
    for shard, info in zip(shards, infos):
        if any(k not in shard.files for k in required):
            raise ValueError("Missing shard arrays")
        index = shard["manifest_index"]
        if index.ndim != 1 or index.dtype.kind != "i":
            raise ValueError("manifest_index must be a 1-D signed integer array")
        expected = np.arange(info["shard"], info["manifest_records"], info["num_shards"])
        if not np.array_equal(np.sort(index), expected):
            raise ValueError("Incorrect positions for shard")
        for k in required:
            a = shard[k]
            if a.ndim != (2 if k in FEATURE_ARRAYS else 1) or a.shape[0] != len(index):
                raise ValueError(f"Invalid row alignment: {k}")
            if k in FEATURE_ARRAYS:
                if a.dtype != np.float32 or a.shape[1] == 0 or not np.isfinite(a).all():
                    raise ValueError(f"Invalid feature matrix: {k}")
                if k == "zero_shot":
                    if a.shape[1] != len(MATERIALS):
                        raise ValueError("Incorrect zero_shot width")
                else:
                    hidden_widths.add(a.shape[1])
        for k, kinds in (("key", "U"), ("split", "U"), ("label", "i"),
                         ("cue_strength", "fiu")):
            if shard[k].dtype.kind not in kinds:
                raise ValueError(f"Invalid metadata dtype: {k}")
    if len(hidden_widths) != 1:
        raise ValueError("Inconsistent hidden-state widths")


def merge_shards(shard_paths, out):
    """Concatenate shard files in manifest order after checking they form one complete run."""
    shards = [np.load(path) for path in sorted(map(str, shard_paths))]
    if not shards:
        raise ValueError("No shard files given")
    infos = [json.loads(s["provenance"].item()) for s in shards]
    for info in infos:
        fields = ("shard", "num_shards", "manifest_records")
        if any(type(info.get(k)) is not int for k in fields):
            raise ValueError("Shard provenance counts and IDs must be integers")
        shard, count, total = (info[k] for k in fields)
        if not (1 <= count <= total and 0 <= shard < count):
            raise ValueError("Invalid shard provenance counts or ID")
    common = [{k: v for k, v in i.items() if k != "shard"} for i in infos]
    if any(c != common[0] for c in common):
        raise ValueError("Shards differ in model, versions, manifest or shard count")
    if sorted(i["shard"] for i in infos) != list(range(common[0]["num_shards"])):
        raise ValueError("Shards are missing or duplicated")
    check_shards(shards, infos)
    merged = {k: np.concatenate([s[k] for s in shards]) for k in FEATURE_ARRAYS + META_ARRAYS}
    order = np.argsort(merged["manifest_index"], kind="stable")
    merged = {k: v[order] for k, v in merged.items()}
    if not np.array_equal(merged["manifest_index"], np.arange(common[0]["manifest_records"])):
        raise ValueError("Shards do not cover every manifest record exactly once")
    info = {**common[0], "merged_shards": len(shards)}
    info.pop("num_shards")
    np.savez(out, **merged, provenance=json.dumps(info))
    return len(order)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--limit", type=int, help="only the first N records (smoke test)")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", type=Path, nargs="+",
                        help="merge these shard files into --out instead of extracting")
    args = parser.parse_args()
    extraction_flags = {"--dataset", "--model", "--device", "--local-files-only", "--limit",
                        "--shard", "--num-shards"}
    if args.merge_shards and {a.split("=", 1)[0] for a in sys.argv[1:]} & extraction_flags:
        parser.error("--merge-shards cannot be combined with extraction options")
    if args.merge_shards:
        count = merge_shards(args.merge_shards, args.out)
        print(f"merged {count} records -> {args.out}")
        return
    if args.dataset is None:
        parser.error("--dataset is required unless --merge-shards is given")
    count = extract(args.dataset, args.out, args.model, args.device, args.local_files_only,
                    args.limit, args.shard, args.num_shards)
    print(f"wrote {count} records -> {args.out}")


if __name__ == "__main__":
    main()

"""Generate cups and render the wrist-camera image an episode would show the VLM.

Each cup is built with ``cups.make_cups.build_cup`` and rendered through ``Knock2SeeEnv``
(reset only, no actions), so a dataset image is exactly the episode's ``initial_rgb``.
The same (seed, index) gives the same colour, size and noise at every cue strength; only
the material cues move. Stream, test and (optional) val cups use different seeds, so test
and val cups are held-out instances; val is for watching training, test for the result.

Layout: ``<out>/cs_<cue>/<split>/cup_<index>/`` (cup files, ``rgb.png``, ``record.json``).
Shards split the work for Slurm arrays; ``--merge`` checks that every requested cup exists
exactly once and writes ``manifest.jsonl``. Materials interleave by index, so keys and
folder names are label-decodable metadata: never give them to a model.
"""
import argparse
import json
import math
import os
from pathlib import Path

SPLIT_SEEDS = {"stream": 1000, "test": 2000, "val": 3000}
MATERIAL_ORDER = ("ceramic", "glass", "metal", "plastic")  # cup index % 4, as in cups.make_cups
OPTIONAL_SPLITS = ("val",)


def check_request(cue_strengths, per_material):
    if not cue_strengths or any(not math.isfinite(c) or not 0 <= c <= 1 for c in cue_strengths):
        raise ValueError("Cue strengths must be finite values in [0, 1]")
    if len({f"{c:.2f}" for c in cue_strengths}) != len(cue_strengths):
        raise ValueError("Cue strengths collide at directory precision (two decimals)")
    if (not set(per_material) <= set(SPLIT_SEEDS)
            or any(per_material.get(s, 0) < 1 for s in SPLIT_SEEDS if s not in OPTIONAL_SPLITS)
            or any(per_material.get(s, 0) < 0 for s in OPTIONAL_SPLITS)):
        raise ValueError("Need a positive per-material count for stream and test (val may be 0)")


def jobs(cue_strengths, per_material, only=None):
    """All (cue_strength, split, index) triples; materials interleave by index.
    ``only`` keeps the cups of one material (same seeds and indices, so the same cups)."""
    check_request(cue_strengths, per_material)
    if only is not None and only not in MATERIAL_ORDER:
        raise ValueError(f"Unknown material {only}")
    return [(round(cue, 2), split, index) for cue in cue_strengths for split in SPLIT_SEEDS
            for index in range(4 * per_material.get(split, 0))
            if only is None or index % len(MATERIAL_ORDER) == MATERIAL_ORDER.index(only)]


def cup_dir(out, cue, split, index):
    return Path(out) / f"cs_{cue:.2f}" / split / f"cup_{index:04d}"


def build(out, cue_strengths, per_material, shard=0, num_shards=1,
          camera="robot0_eye_in_hand", size=256, only=None):
    os.environ.setdefault("MUJOCO_GL", "egl")
    from PIL import Image
    from cups.make_cups import MATERIALS, build_cup
    if tuple(MATERIALS) != MATERIAL_ORDER:
        raise ValueError("cups.make_cups.MATERIALS changed order; update MATERIAL_ORDER")
    from knock2see_sim import Knock2SeeEnv

    mine = [job for k, job in enumerate(jobs(cue_strengths, per_material, only))
            if k % num_shards == shard]
    catalog, metas = {}, {}
    for cue, split, index in mine:
        folder = cup_dir(out, cue, split, index)
        material = MATERIALS[index % len(MATERIALS)]
        meta = build_cup(folder.parent, folder.name, material, cue_strength=cue,
                         seed=SPLIT_SEEDS[split], index=index)
        key = f"{cue:.2f}/{split}/{folder.name}"
        catalog[key], metas[key] = folder / "cup.xml", (cue, split, index, meta)
    with Knock2SeeEnv(cup_catalog=catalog, camera=camera, image_size=size,
                      allow_knock=False) as env:
        for key, (cue, split, index, meta) in metas.items():
            obs, _ = env.reset(seed=0, cup_id=key)
            folder = catalog[key].parent
            Image.fromarray(obs["initial_rgb"]).save(folder / "rgb.png")
            record = {"key": key, "cue_strength": cue, "split": split, "index": index,
                      "material": meta["material"], "scale": meta["nuisance"]["scale"],
                      "image": str(folder / "rgb.png"), "xml": str(catalog[key]),
                      "camera": camera, "size": size}
            (folder / "record.json").write_text(json.dumps(record, indent=2))
            env.abort()
    return len(mine)


def merge(out, cue_strengths, per_material, only=None):
    """Write manifest.jsonl after checking the inventory matches the request exactly."""
    records = sorted((json.loads(p.read_text()) for p in Path(out).glob("cs_*/*/cup_*/record.json")),
                     key=lambda r: (r["cue_strength"], r["split"], r["index"]))
    expected = set(jobs(cue_strengths, per_material, only))
    actual = [(round(r["cue_strength"], 2), r["split"], r["index"]) for r in records]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        missing, extra = len(expected - set(actual)), len(set(actual) - expected)
        raise ValueError(f"Dataset has {missing} missing, {extra} unexpected and "
                         f"{len(actual) - len(set(actual))} duplicate records")
    if len({(r["camera"], r["size"]) for r in records}) != 1:
        raise ValueError("Records were rendered with different camera/size settings")
    for record in records:
        for field in ("image", "xml"):
            if not Path(record[field]).is_file():
                raise ValueError(f"Missing {field}: {record[field]}")
    with (Path(out) / "manifest.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cue-strengths", type=float, nargs="+", default=[1.0, 0.75, 0.5, 0.25, 0.0])
    parser.add_argument("--stream-per-material", type=int, default=120)
    parser.add_argument("--test-per-material", type=int, default=50)
    parser.add_argument("--val-per-material", type=int, default=0,
                        help="held-out cups for watching training (lora.py logs val_* metrics)")
    parser.add_argument("--only-material", choices=MATERIAL_ORDER,
                        help="render (and merge) only the cups of this material")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--merge", action="store_true", help="only validate and write manifest.jsonl")
    args = parser.parse_args()
    per_material = {"stream": args.stream_per_material, "test": args.test_per_material,
                    "val": args.val_per_material}
    try:
        check_request(args.cue_strengths, per_material)
    except ValueError as exc:
        parser.error(str(exc))
    if args.merge:
        records = merge(args.out, args.cue_strengths, per_material, args.only_material)
        print(f"{len(records)} records -> {args.out / 'manifest.jsonl'}")
        return
    if not 0 <= args.shard < args.num_shards:
        parser.error("need 0 <= shard < num-shards")
    count = build(args.out, args.cue_strengths, per_material, args.shard, args.num_shards,
                  size=args.size, only=args.only_material)
    print(f"shard {args.shard}/{args.num_shards}: rendered {count} cups", flush=True)


if __name__ == "__main__":
    main()

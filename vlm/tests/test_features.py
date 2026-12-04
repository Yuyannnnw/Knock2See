"""Sharded feature extraction: shard coverage, merge checks, CLI rules, shard/whole equivalence."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from knock2see_vlm import features as F


def fake_shard(path, positions, shard, num_shards, total, rows=None, dtype=np.float32,
               width=3, **provenance):
    """A well-formed shard unless rows/dtype/width/provenance are overridden."""
    n = len(positions)
    rows = n if rows is None else rows
    info = {"model_commit": "abc", "manifest_sha256": "m", "shard": shard,
            "num_shards": num_shards, "manifest_records": total, **provenance}
    arrays = {k: np.full((rows, 4 if k == "zero_shot" else width), 0.25, dtype)
              for k in F.FEATURE_ARRAYS}
    np.savez(path, **arrays, key=np.array([f"k{p}" for p in positions]),
             cue_strength=np.zeros(n), split=np.array(["stream"] * n),
             label=np.array(positions) % 4, manifest_index=np.array(positions, dtype=int),
             provenance=json.dumps(info))


def complete_set(directory, total=7, num_shards=3):
    paths = []
    for s in range(num_shards):
        paths.append(Path(directory, f"s{s}.npz"))
        fake_shard(paths[-1], F.shard_positions(total, s, num_shards), s, num_shards, total)
    return paths


class ShardTest(unittest.TestCase):
    def test_positions_partition_the_manifest(self):
        parts = [F.shard_positions(10, s, 3) for s in range(3)]
        self.assertEqual(sorted(p for part in parts for p in part), list(range(10)))
        for bad in ((10, 3, 3), (10, True, 3), (10, 0, 0)):
            with self.assertRaises(ValueError):
                F.shard_positions(*bad)

    def test_merge_restores_order(self):
        with tempfile.TemporaryDirectory() as d:
            paths, out = complete_set(d), Path(d, "all.npz")
            self.assertEqual(F.merge_shards(paths, out), 7)
            merged = np.load(out)
            np.testing.assert_array_equal(merged["manifest_index"], np.arange(7))
            self.assertEqual(list(merged["key"]), [f"k{p}" for p in range(7)])
            info = json.loads(merged["provenance"].item())
            self.assertEqual(info["merged_shards"], 3)
            self.assertNotIn("shard", info)
            self.assertNotIn("num_shards", info)

    def test_merge_rejects_bad_sets(self):
        with tempfile.TemporaryDirectory() as d:
            paths, out = complete_set(d), Path(d, "all.npz")
            bad = Path(d, "bad.npz")
            cases = {
                "missing shard": paths[:2],
                "duplicated shard": [paths[0], paths[0], paths[1]],
            }
            for name, shard_set in cases.items():
                with self.subTest(name), self.assertRaises(ValueError):
                    F.merge_shards(shard_set, out)
            variants = {
                "different model": dict(model_commit="xyz"),
                "stale manifest": dict(manifest_sha256="old"),
                "misaligned rows": dict(rows=1),
                "float64 features": dict(dtype=np.float64),
                "different width": dict(width=5),
            }
            for name, override in variants.items():
                fake_shard(bad, F.shard_positions(7, 2, 3), 2, 3, 7, **override)
                with self.subTest(name), self.assertRaises(ValueError):
                    F.merge_shards(paths[:2] + [bad], out)
            fake_shard(bad, F.shard_positions(7, 2, 3), 2, 3, 7)
            with np.load(bad) as shard:
                arrays = dict(shard)
            good_info = json.loads(arrays["provenance"].item())
            for name, change in {"boolean id": dict(shard=True), "float count": dict(num_shards=3.0),
                                 "fewer records than shards": dict(manifest_records=2)}.items():
                np.savez(bad, **{**arrays, "provenance": json.dumps({**good_info, **change})})
                with self.subTest(name), self.assertRaises(ValueError):
                    F.merge_shards(paths[:2] + [bad], out)
            for name, change in {"byte-string split": ("split", arrays["split"].astype("S")),
                                 "unsigned labels": ("label", arrays["label"].astype(np.uint64))}.items():
                np.savez(bad, **{**arrays, change[0]: change[1]})
                with self.subTest(name), self.assertRaises(ValueError):
                    F.merge_shards(paths[:2] + [bad], out)
            # Unique shard ids but wrong positions: shard 2 claims shard 1's rows.
            fake_shard(bad, F.shard_positions(7, 1, 3), 2, 3, 7)
            with self.assertRaises(ValueError):
                F.merge_shards(paths[:2] + [bad], out)

    def test_empty_shards_are_rejected_before_loading_the_model(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "manifest.jsonl").write_text("".join(
                json.dumps({"key": str(k)}) + "\n" for k in range(3)))
            with mock.patch.object(F, "QwenMaterialPredictor",
                                   side_effect=AssertionError("model loaded")):
                with self.assertRaises(ValueError):
                    F.extract(d, Path(d, "x.npz"), shard=0, num_shards=4)
                with self.assertRaises(ValueError):
                    F.extract(d, Path(d, "x.npz"), limit=2, shard=0, num_shards=3)

    def test_merge_mode_rejects_extraction_flags(self):
        for extra in (["--limit", "0"], ["--shard", "1"], ["--dataset", "x"], ["--lim", "3"]):
            argv = ["features", "--merge-shards", "a.npz", "--out", "b.npz", *extra]
            with self.subTest(extra), mock.patch("sys.argv", argv), \
                    mock.patch.object(F, "merge_shards", side_effect=AssertionError("merged")):
                with self.assertRaises(SystemExit):
                    F.main()


try:
    from test_lora import CONFIG, PROCESSOR, tiny_model
except ImportError:
    CONFIG = None


@unittest.skipIf(CONFIG is None, "tiny Qwen test dependencies unavailable")
class ShardedExtractionTest(unittest.TestCase):
    def test_two_shards_equal_one_pass(self):
        import torch
        from knock2see_vlm.learning import load
        from knock2see_vlm.predictor import MATERIALS, QwenMaterialPredictor

        class Tiny(QwenMaterialPredictor):
            def __init__(self, *args, **kwargs):
                self.temperature, self.processor = 1.0, PROCESSOR
                self.model = tiny_model()
                self.model.requires_grad_(False)
                self.metadata = {"predictor": "TINY-RANDOM-TEST"}
                self.camera = "robot0_eye_in_hand"  # QwenMaterialPredictor.__init__ sets it since 40308c3

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(2)
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(F, "QwenMaterialPredictor", Tiny):
            lines = []
            for k in range(8):  # mixed materials, splits and cue strengths
                image = Path(d, f"{k}.png")
                Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)).save(image)
                lines.append(json.dumps({"key": f"cup_{k}", "cue_strength": [0.5, 1.0][k // 4],
                                         "split": ["stream", "test"][(k // 2) % 2],
                                         "material": MATERIALS[k % 4], "image": str(image)}))
            Path(d, "manifest.jsonl").write_text("\n".join(lines) + "\n")
            F.extract(d, Path(d, "whole.npz"))
            for s in range(3):
                F.extract(d, Path(d, f"part{s}.npz"), shard=s, num_shards=3)
            F.merge_shards([Path(d, f"part{s}.npz") for s in range(3)], Path(d, "merged.npz"))
            whole, merged = np.load(Path(d, "whole.npz")), np.load(Path(d, "merged.npz"))
            for k in F.META_ARRAYS:
                np.testing.assert_array_equal(merged[k], whole[k])
            for k in F.FEATURE_ARRAYS:
                self.assertEqual(merged[k].dtype, whole[k].dtype)
                np.testing.assert_allclose(merged[k], whole[k], rtol=1e-5, atol=1e-5)
            for cue in (0.5, 1.0):
                for view in ("full_last", "full_image", "crop_last", "crop_image"):
                    for a, b in zip(load(Path(d, "merged.npz"), cue, view),
                                    load(Path(d, "whole.npz"), cue, view)):
                        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()

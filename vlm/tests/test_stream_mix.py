import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from knock2see_vlm.dataset import MATERIAL_ORDER, jobs
from knock2see_vlm.lora import load_split, parse_mix


def fake_dataset(folder, per_material=5):
    """A manifest with interleaved materials (index % 4), like dataset.py writes."""
    lines = []
    for split in ("stream", "test"):
        for index in range(4 * per_material):
            image = Path(folder) / f"{split}_{index}.png"
            Image.new("RGB", (256, 256), (index, 0, 0)).save(image)
            lines.append(json.dumps({"cue_strength": 1.0, "split": split, "index": index,
                                     "material": MATERIAL_ORDER[index % 4], "image": str(image)}))
    (Path(folder) / "manifest.jsonl").write_text("\n".join(lines) + "\n")


class StreamMixTest(unittest.TestCase):
    def test_only_material_jobs(self):
        glass = jobs([1.0], {"stream": 5, "test": 1}, only="glass")
        self.assertEqual([j for j in glass if j[1] == "stream"],
                         [(1.0, "stream", i) for i in (1, 5, 9, 13, 17)])
        self.assertEqual(len(jobs([1.0], {"stream": 5, "test": 1})), 24)
        with self.assertRaises(ValueError):
            jobs([1.0], {"stream": 5, "test": 1}, only="wood")

    def test_parse_mix(self):
        self.assertEqual(parse_mix("glass=7, ceramic=2"), {"glass": 7, "ceramic": 2})
        for bad in ("glass", "wood=3", "glass=2,glass=3", "glass=-1"):
            with self.assertRaises(ValueError):
                parse_mix(bad)

    def test_load_split_mix(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_dataset(tmp)
            images, labels = load_split(tmp, 1.0, "full", "stream", mix={"glass": 4, "metal": 1})
            self.assertEqual(sorted(labels.tolist()), [1, 1, 1, 1, 2])
            self.assertEqual([im.getpixel((0, 0))[0] for im in images], [1, 2, 5, 9, 13])  # first by index
            _, all_labels = load_split(tmp, 1.0, "full", "stream")
            self.assertEqual(len(all_labels), 20)
            with self.assertRaises(ValueError):
                load_split(tmp, 1.0, "full", "stream", mix={"glass": 6})


if __name__ == "__main__":
    unittest.main()

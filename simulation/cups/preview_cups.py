"""Render the generated cups with plain MuJoCo (no robosuite) and tile them into one image.

Rows are materials, columns are cups. Every cup is rendered alone with the same camera,
light and floor, so the only differences come from the cup itself.

    pip install mujoco
    python preview_cups.py --cups generated/cups
    python preview_cups.py --cups generated/cups --hide-labels   # blind check: can you tell them apart?

On Colab or headless Linux, MUJOCO_GL=egl is set automatically when there is no display.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

if sys.platform.startswith("linux") and "DISPLAY" not in os.environ:
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

IMAGE_SIZE = 256


def build_preview_scene(cup_xml: Path) -> Path:
    """Add floor, light, sky and camera to a copy of cup.xml, saved next to it so asset paths still resolve."""
    tree = ET.parse(cup_xml)
    root = tree.getroot()

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", ambient="0.2 0.2 0.2", diffuse="0.2 0.2 0.2", specular="0 0 0")

    ET.SubElement(root.find("asset"), "texture", type="skybox", builtin="gradient",
                  rgb1="0.95 0.95 0.95", rgb2="0.55 0.58 0.62", width="256", height="256")

    world = root.find("worldbody")
    # Overhead light: soft shading and the shadow.
    ET.SubElement(world, "light", pos="-0.1 -0.1 0.5", dir="0.1 0.1 -0.5",
                  diffuse="0.5 0.5 0.5", specular="0.1 0.1 0.1")
    # Low side light near table height: the only way a highlight lands on a near-vertical
    # wall seen from above, so this is the light that shows gloss.
    ET.SubElement(world, "light", pos="0.30 -0.18 0.02", dir="-0.30 0.18 0.04",
                  diffuse="0.45 0.45 0.45", specular="0.9 0.9 0.9", castshadow="false")
    # Floor sits 0.5 mm below the cup so the two bottom faces do not flicker.
    ET.SubElement(world, "geom", type="plane", pos="0 0 -0.0005", size="2 2 0.01", rgba="0.78 0.76 0.72 1")
    # Looks at (0, 0, 0.05) from 30 cm away, 25 degrees above the table.
    ET.SubElement(world, "camera", name="preview", pos="0 -0.2719 0.1768",
                  xyaxes="1 0 0 0 0.4226 0.9063", fovy="45")

    scene = cup_xml.with_name("preview_scene.xml")
    tree.write(scene)
    return scene


def render(scene: Path) -> Image.Image:
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=IMAGE_SIZE, width=IMAGE_SIZE)
    try:
        renderer.update_scene(data, camera="preview")
        return Image.fromarray(renderer.render().copy())
    finally:
        close = getattr(renderer, "close", None)  # mujoco 2.x has no Renderer.close()
        if close is not None:
            close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a preview grid of generated cups.")
    parser.add_argument("--cups", type=Path, default=Path(__file__).parent / "generated" / "cups")
    parser.add_argument("--out", type=Path, default=None, help="default: <cups>/preview_grid.png")
    parser.add_argument("--hide-labels", action="store_true", help="label cups by id only, not material")
    args = parser.parse_args()

    index = json.loads((args.cups / "index.json").read_text())
    rows = {m: [c for c in index["cups"] if c["material"] == m] for m in index["materials"]}
    cols = max(len(cups) for cups in rows.values())
    grid = Image.new("RGB", (cols * IMAGE_SIZE, len(rows) * IMAGE_SIZE), "white")
    draw = ImageDraw.Draw(grid)

    for row, (material, cups) in enumerate(rows.items()):
        for col, cup in enumerate(cups):
            folder = args.cups / cup["folder"]
            image = render(build_preview_scene(folder / "cup.xml"))
            image.save(folder / "preview.png")
            x, y = col * IMAGE_SIZE, row * IMAGE_SIZE
            grid.paste(image, (x, y))
            label = cup["id"] if args.hide_labels else f"{material} / {cup['id']}"
            draw.text((x + 6, y + 6), label, fill=(0, 0, 0))

    out = args.out or args.cups / "preview_grid.png"
    grid.save(out)
    print(f"Saved {out} (cue_strength={index['cue_strength']})")


if __name__ == "__main__":
    main()

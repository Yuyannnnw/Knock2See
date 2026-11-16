"""Shared cup catalog for browser and episode interfaces."""

import json
from pathlib import Path


def cup_catalog():
    """Build twelve selectable cups and discover the user's CLI-generated dataset."""
    from cups.make_cups import build_cup, MATERIALS
    import cups
    generated = Path(cups.__file__).resolve().parent / "generated"
    catalog = []
    for index in range(12):
        material = MATERIALS[index // 3]
        cup_id = f"cup_{index:04d}"
        build_cup(generated / "browser", cup_id, material, cue_strength=1.0, seed=0, index=index)
        catalog.append({"id": f"browser:{cup_id}", "label": f"{material.title()} · {cup_id}",
                        "path": generated / "browser" / cup_id / "cup.xml"})
    for xml in sorted((generated / "cups").glob("*/cup.xml")):
        meta = json.loads((xml.parent / "meta.json").read_text())
        catalog.append({"id": f"dataset:{xml.parent.name}",
                        "label": f"{meta['material'].title()} · {xml.parent.name} (dataset)",
                        "path": xml})
    return catalog


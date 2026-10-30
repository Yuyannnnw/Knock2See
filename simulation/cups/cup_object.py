"""robosuite object for one generated cup. Needs robosuite; not needed to make or preview cups.

    cup = CupObject("cup0", "generated/cups/cup_0000/cup.xml")
    cup.material  # "ceramic" / "glass" / "metal" / "plastic"

Built like robosuite's CanObject: a free joint, and the mesh geom is used for both
collision (MuJoCo takes its convex hull) and the rendered visual copy.
"""
from __future__ import annotations

import json
from pathlib import Path

from robosuite.models.objects import MujocoXMLObject


class CupObject(MujocoXMLObject):
    def __init__(self, name: str, xml_path: str | Path):
        xml_path = Path(xml_path).resolve()
        super().__init__(
            str(xml_path),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,
        )
        self.meta = json.loads((xml_path.parent / "meta.json").read_text())
        self.material = self.meta["material"]

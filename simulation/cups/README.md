# Cups

Procedural cup objects for the tabletop scene: one cup shape in four materials (ceramic,
glass, metal, plastic). The browser and episode wrapper use these cups by default;
they also replace the optional cube in [`make_env`](../knock2see_sim/environment.py).

## Files

| File | Needs | What it does |
|---|---|---|
| `make_cups.py` | numpy, Pillow | Generates cups: mesh, texture, MJCF, metadata |
| `preview_cups.py` | + `mujoco` | Renders every cup with the same camera and tiles them into one image |
| `cup_object.py` | + `robosuite` | Loads a generated cup as a robosuite object |
| `catalog.py` | numpy, Pillow | Shared browser/episode catalog: generates twelve default cups and discovers CLI-generated cups |

## Run

Use the simulation environment from [`../README.md`](../README.md); it already has
everything these scripts need. From `simulation/`:

```bash
.venv/bin/python cups/make_cups.py --per-material 3 --cue-strength 1.0 --seed 0
.venv/bin/python cups/preview_cups.py
```

```python
from cups.cup_object import CupObject   # run from simulation/
cup = CupObject("cup0", "cups/generated/cups/cup_0000/cup.xml")
```

Tested in WSL Ubuntu with the pinned versions (robosuite 1.5.1, MuJoCo 3.3.0, Python 3.11):
cups load into a robosuite `TableArena` and settle upright. Each cup mesh is about 1.2 MB.

Lighting matters: with robosuite's single default light, gloss is barely visible and only
glass translucency shows. The preview adds a low side light for this reason; the task
scene needs one too.

Output goes to `cups/generated/cups/` (git-ignored): one folder per cup with `cup.obj`,
`cup.png`, `cup.xml`, `meta.json`, `preview.png`, plus `index.json` and
`preview_grid.png`. `--hide-labels` hides the material names in the grid for a blind check.

## Select a cup

With `--per-material 3`, IDs `cup_0000`–`cup_0002` are ceramic, `cup_0003`–`cup_0005`
are glass, `cup_0006`–`cup_0008` are metal, and `cup_0009`–`cup_0011` are plastic.

- **Skills CLI:** pass `--object cups/generated/cups/cup_0004/cup.xml` to
  `python -m knock2see_sim.primitives`.
- **Browser:** choose **Cup to pick up**. The shared catalog rebuilds twelve default cups
  in `cups/generated/browser/` using seed 0 and cue strength 1.0, and discovers existing
  `cups/generated/cups/` entries at startup (labelled **dataset** in the dropdown).
- **Episode API:** `reset(cup_id="browser:cup_0004")` selects a default cup;
  `reset(cup_id="dataset:cup_0004")` selects the CLI-generated one. Omit the ID for
  seeded sampling. A private `cup_catalog` mapping can restrict the available objects.

Both generated directories are git-ignored. The catalog does not overwrite the CLI dataset.
See the [simulation guide](../README.md) and [episode interface](../EPISODES.md) for full commands.

## What differs between cups

Material-dependent cues. Each cup's value is
`shared mean + cue_strength * (material mean - shared mean) + noise`.

| Cue | ceramic | glass | metal | plastic |
|---|---|---|---|---|
| shininess / specular | 0.50 | 0.80 | 0.90 | 0.20–0.25 |
| alpha (1 = opaque) | 1.00 | 0.45 | 1.00 | 1.00 |
| brushed texture | 0 | 0 | 0.60 | 0 |
| wall / rim thickness | 5.0 mm | 2.5 mm | 0.8 mm | 2.0 mm |
| bottom thickness | 6 mm | 10 mm | 1 mm | 2 mm |

Alpha is the exception: ceramic and metal are always opaque, and glass/plastic mix toward
opaque (noise scaled by `cue_strength` too), so at `cue_strength` 0 every cup is opaque.

Random but independent of material: colour (HSV) and overall size (x0.8–1.2 of a base cup
with 6.2 cm rim diameter, 5.0 cm base diameter and 7.5 cm height). The base is small enough
for the Panda gripper's top-down grasp at every size.

Fixed for every cup: shape outline, mass (0.2 kg), friction, collision shape
(MuJoCo uses the mesh's convex hull).

Not used on purpose: colour tied to material (a shortcut), a ceramic-only speckle
texture (also a shortcut, and most real ceramic cups are plain), environment reflections
and refraction (MuJoCo's renderer cannot do them on curved meshes).

The same `--seed` with a different `--cue-strength` gives the same cups (colour, size,
noise, texture pattern); only the material cues move. Use this to make easy / medium /
hard sets and compare them side by side.

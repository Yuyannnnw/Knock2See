"""Generate Knock2See cups: one cup shape in four materials.

Each cup gets its own folder with:
  cup.obj    mesh with texture coordinates and normals
  cup.png    detail texture (brushed streaks on metal), multiplied by the cup colour
  cup.xml    MJCF in robosuite's object layout (same as robosuite's can.xml)
  meta.json  material, cue values, nuisance values and dimensions

Only numpy and Pillow are needed. MuJoCo and robosuite are not imported here.

Example:
    python make_cups.py --out generated/cups --per-material 3 --cue-strength 1.0 --seed 0

The same --seed with a different --cue-strength gives the same cups (colour, size,
noise, texture pattern); only the material cues move toward or away from each other.
"""
from __future__ import annotations

import argparse
import colorsys
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

MATERIALS = ("ceramic", "glass", "metal", "plastic")

# ---------------------------------------------------------------------------
# Material-dependent cues: per-material means.
# shininess, specular, alpha, brush are in [0, 1]; wall/bottom are in mm.
# brush = circumferential streaks (metal-like).
# ---------------------------------------------------------------------------
CUE_MEANS = {
    "ceramic": dict(shininess=0.50, specular=0.50, alpha=1.00, brush=0.00, wall_mm=5.0, bottom_mm=6.0),
    "glass":   dict(shininess=0.80, specular=0.80, alpha=0.45, brush=0.00, wall_mm=2.5, bottom_mm=10.0),
    "metal":   dict(shininess=0.90, specular=0.90, alpha=1.00, brush=0.60, wall_mm=0.8, bottom_mm=1.0),
    "plastic": dict(shininess=0.20, specular=0.25, alpha=1.00, brush=0.00, wall_mm=2.0, bottom_mm=2.0),
}
CUE_NAMES = tuple(CUE_MEANS["ceramic"])
# Per-cup noise (standard deviation) added after mixing, so classes overlap.
CUE_NOISE = dict(shininess=0.08, specular=0.08, alpha=0.08, brush=0.08, wall_mm=0.5, bottom_mm=1.0)
CUE_RANGE = dict(shininess=(0.0, 1.0), specular=(0.0, 1.0), alpha=(0.15, 1.0),
                 brush=(0.0, 1.0), wall_mm=(0.6, 8.0), bottom_mm=(0.8, 14.0))
SHARED_MEAN = {name: float(np.mean([CUE_MEANS[m][name] for m in MATERIALS])) for name in CUE_NAMES}
OPAQUE_MATERIALS = ("ceramic", "metal")  # never translucent: alpha is always 1

# ---------------------------------------------------------------------------
# Material-independent settings.
# ---------------------------------------------------------------------------
# Metres, before scaling. Sized so that even the largest cup (scale 1.2) fits the Panda's
# top-down grasp: the fingers can only reach the top ~3 cm of a cup, and
# knock2see_sim/primitives.py accepts at most 7.2 cm across there (scale 1.2 gives ~7.0 cm).
BASE_SHAPE = dict(top_radius=0.031, bottom_radius=0.025, height=0.075)
SCALE_RANGE = (0.8, 1.2)        # random overall size
SATURATION_RANGE = (0.0, 0.7)   # random colour (HSV), hue is uniform
VALUE_RANGE = (0.55, 0.95)
MASS_KG = 0.2                   # same for every cup
SECTIONS = 96                   # mesh resolution around the cup
RING_SPACING = 0.003            # metres between vertex rings; MuJoCo lights per vertex, so highlights need rings
TEXTURE_SIZE = (512, 256)       # (width along the circumference, height along the profile)


def sample_cup(material: str, cue_strength: float, rng: np.random.Generator) -> dict:
    """Sample one cup's cues and nuisances. Draw order is fixed so cue_strength changes only the cues."""
    # Nuisances, independent of material.
    hue = rng.uniform(0.0, 1.0)
    sat = rng.uniform(*SATURATION_RANGE)
    val = rng.uniform(*VALUE_RANGE)
    color = colorsys.hsv_to_rgb(hue, sat, val)
    scale = rng.uniform(*SCALE_RANGE)

    # Material cues: shared mean + s * (material mean - shared mean) + noise.
    noise = rng.standard_normal(len(CUE_NAMES))
    cues = {}
    for name, eps in zip(CUE_NAMES, noise):
        if name == "alpha":
            # Alpha mixes toward fully opaque instead of the shared mean, and its noise also
            # scales with s, so at s = 0 every cup is opaque and translucency gives nothing away.
            if material in OPAQUE_MATERIALS:
                cues[name] = 1.0
                continue
            mean = 1.0 - cue_strength * (1.0 - CUE_MEANS[material][name])
            spread = cue_strength * CUE_NOISE[name]
        else:
            mean = SHARED_MEAN[name] + cue_strength * (CUE_MEANS[material][name] - SHARED_MEAN[name])
            spread = CUE_NOISE[name]
        low, high = CUE_RANGE[name]
        cues[name] = float(np.clip(mean + spread * eps, low, high))

    return dict(material=material, cue_strength=cue_strength, cues=cues,
                nuisance=dict(color_rgb=[float(c) for c in color], scale=float(scale)))


def cup_dimensions(cup: dict) -> dict:
    """Cup dimensions in metres: shape is fixed, only scale, wall and bottom thickness vary."""
    s = cup["nuisance"]["scale"]
    return dict(top_radius=BASE_SHAPE["top_radius"] * s,
                bottom_radius=BASE_SHAPE["bottom_radius"] * s,
                height=BASE_SHAPE["height"] * s,
                wall=cup["cues"]["wall_mm"] / 1000.0,
                bottom=cup["cues"]["bottom_mm"] / 1000.0)


def cup_profile(top_radius, bottom_radius, height, wall, bottom) -> np.ndarray:
    """Closed (radius, z) outline of the cup cross-section. Starts and ends on the axis."""
    inner_bottom_radius = bottom_radius + (top_radius - bottom_radius) * bottom / height - wall
    if inner_bottom_radius <= 0 or bottom >= height:
        raise ValueError("wall or bottom too thick for this cup size")
    return np.array([
        [0.0, 0.0],                       # outer bottom centre
        [bottom_radius, 0.0],             # outer bottom edge
        [top_radius, height],             # outer rim
        [top_radius - wall, height],      # inner rim (rim thickness = wall)
        [inner_bottom_radius, bottom],    # inner wall meets the floor
        [0.0, bottom],                    # inner floor centre
    ])


def revolve(profile: np.ndarray, sections: int = SECTIONS):
    """Revolve a (radius, z) polyline around the z axis.

    Each profile segment gets its own vertex rings (one every RING_SPACING), so the
    corners stay sharp, and the seam column is duplicated so texture coordinates do not
    wrap. Returns vertices (N, 3), uvs (N, 2), normals (N, 3) and faces (M, 3).
    """
    seg_len = np.linalg.norm(np.diff(profile, axis=0), axis=1)
    v_at = np.concatenate([[0.0], np.cumsum(seg_len)]) / seg_len.sum()
    theta = np.linspace(0.0, 2.0 * np.pi, sections + 1)
    cos, sin = np.cos(theta), np.sin(theta)
    u = theta / (2.0 * np.pi)

    verts, uvs, norms, faces = [], [], [], []
    count = 0
    for j in range(len(profile) - 1):
        p0, p1 = profile[j], profile[j + 1]
        n_r, n_z = p1[1] - p0[1], -(p1[0] - p0[0])   # outward normal in the (radius, z) plane
        length = math.hypot(n_r, n_z)
        n_r, n_z = n_r / length, n_z / length
        rings = max(1, math.ceil(seg_len[j] / RING_SPACING))
        prev_start, prev_r = None, 0.0
        for t in np.linspace(0.0, 1.0, rings + 1):
            r, z = p0 + t * (p1 - p0)
            v = v_at[j] + t * (v_at[j + 1] - v_at[j])
            start = count
            verts.append(np.stack([r * cos, r * sin, np.full_like(theta, z)], axis=1))
            uvs.append(np.stack([u, np.full_like(theta, v)], axis=1))
            norms.append(np.stack([n_r * cos, n_r * sin, np.full_like(theta, n_z)], axis=1))
            count += sections + 1
            if prev_start is not None:
                for k in range(sections):
                    a, b = prev_start + k, prev_start + k + 1
                    c, d = start + k, start + k + 1
                    if prev_r > 1e-9:   # this triangle collapses when the lower ring is on the axis
                        faces.append((a, b, d))
                    if r > 1e-9:        # this one collapses when the upper ring is on the axis
                        faces.append((a, d, c))
            prev_start, prev_r = start, r

    verts, uvs, norms = np.concatenate(verts), np.concatenate(uvs), np.concatenate(norms)
    faces = np.asarray(faces, dtype=np.int64)
    return orient_outward(verts, norms, faces) + (uvs,)


def signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)


def orient_outward(verts, norms, faces):
    """Safety check: make face winding and vertex normals point out of the solid."""
    if signed_volume(verts, faces) < 0:
        faces = faces[:, ::-1].copy()
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    if np.einsum("ij,ij->i", face_normals, norms[faces[:, 0]]).sum() < 0:
        norms = -norms
    return verts, norms, faces


def make_texture(brush: float, rng: np.random.Generator) -> Image.Image:
    """Grayscale detail texture; MuJoCo multiplies it by the material colour.

    The image is mapped with u around the cup and v along the profile, so image rows
    become circumferential streaks.
    """
    width, height = TEXTURE_SIZE
    img = np.ones((height, width), dtype=np.float32)

    # Brushed streaks: one random value per row, plus a little variation along the row.
    streak = rng.standard_normal((height, 1)) + 0.3 * rng.standard_normal((height, width))
    streak = (streak - streak.min()) / (streak.max() - streak.min())
    img -= 0.35 * brush * streak

    gray = (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)
    return Image.fromarray(np.stack([gray] * 3, axis=-1))  # (H, W, 3) uint8 -> RGB


def write_obj(path: Path, verts, uvs, norms, faces) -> None:
    lines = ["# Knock2See cup"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines += [f"vt {s:.6f} {t:.6f}" for s, t in uvs]
    lines += [f"vn {x:.6f} {y:.6f} {z:.6f}" for x, y, z in norms]
    lines += ["f " + " ".join(f"{i + 1}/{i + 1}/{i + 1}" for i in face) for face in faces]
    path.write_text("\n".join(lines) + "\n")


def write_mjcf(path: Path, cup_id: str, cup: dict, dims: dict) -> None:
    """robosuite object layout: outer body > body 'object' > geom, plus three placement sites."""
    r, g, b = cup["nuisance"]["color_rgb"]
    cues = cup["cues"]
    path.write_text(f"""<mujoco model="{cup_id}">
  <asset>
    <mesh file="cup.obj" name="cup_mesh"/>
    <texture file="cup.png" name="cup_tex" type="2d"/>
    <material name="cup_mat" texture="cup_tex" texrepeat="1 1" texuniform="false"
              rgba="{r:.4f} {g:.4f} {b:.4f} {cues['alpha']:.4f}"
              specular="{cues['specular']:.4f}" shininess="{cues['shininess']:.4f}"/>
  </asset>
  <worldbody>
    <body>
      <body name="object">
        <geom name="cup" type="mesh" mesh="cup_mesh" material="cup_mat" mass="{MASS_KG}" group="0"
              condim="4" friction="0.95 0.3 0.1" solimp="0.998 0.998 0.001" solref="0.001 1"/>
      </body>
      <site rgba="0 0 0 0" size="0.005" pos="0 0 0" name="bottom_site"/>
      <site rgba="0 0 0 0" size="0.005" pos="0 0 {dims['height']:.5f}" name="top_site"/>
      <site rgba="0 0 0 0" size="0.005" pos="{dims['top_radius']:.5f} 0 0" name="horizontal_radius_site"/>
    </body>
  </worldbody>
</mujoco>
""")


def build_cup(out_dir: Path, cup_id: str, material: str, cue_strength: float, seed: int, index: int) -> dict:
    rng = np.random.default_rng([seed, index])
    cup = sample_cup(material, cue_strength, rng)
    dims = cup_dimensions(cup)
    verts, norms, faces, uvs = revolve(cup_profile(**dims))
    texture = make_texture(cup["cues"]["brush"], rng)

    folder = out_dir / cup_id
    folder.mkdir(parents=True, exist_ok=True)
    write_obj(folder / "cup.obj", verts, uvs, norms, faces)
    texture.save(folder / "cup.png")
    write_mjcf(folder / "cup.xml", cup_id, cup, dims)

    meta = dict(id=cup_id, seed=seed, index=index, **cup, dimensions_m=dims, mass_kg=MASS_KG,
                volume_m3=signed_volume(verts, faces), xml="cup.xml")
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Knock2See cups (one shape, four materials).")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "generated" / "cups")
    parser.add_argument("--per-material", type=int, default=3, help="cups per material")
    parser.add_argument("--cue-strength", type=float, default=1.0,
                        help="1 = materials far apart (easy), 0 = identical on average (impossible)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    index, cups = 0, []
    for material in MATERIALS:
        for _ in range(args.per_material):
            cup_id = f"cup_{index:04d}"
            meta = build_cup(args.out, cup_id, material, args.cue_strength, args.seed, index)
            cups.append(dict(id=cup_id, material=material, folder=cup_id))
            print(f"{cup_id}  {material:8s}  wall={meta['cues']['wall_mm']:.1f}mm  "
                  f"bottom={meta['cues']['bottom_mm']:.1f}mm  alpha={meta['cues']['alpha']:.2f}  "
                  f"shininess={meta['cues']['shininess']:.2f}")
            index += 1

    summary = dict(cue_strength=args.cue_strength, seed=args.seed, per_material=args.per_material,
                   materials=list(MATERIALS), cue_means=CUE_MEANS, cue_noise=CUE_NOISE, cups=cups)
    (args.out / "index.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {len(cups)} cups to {args.out}")


if __name__ == "__main__":
    main()

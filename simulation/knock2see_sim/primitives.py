"""Scripted KNOCK / SORT skills for the fixed Knock2See tabletop layout.

Six skills, each a closed-loop sequence of Cartesian waypoints sent through the arm's
OSC_POSE delta controller with the gripper pointing straight down:

    pick           grasp and lift the object (no-op if already held)
    knock          pick the object up (unless already held), carry it to the spawn point,
                   strike it on the table, lift it back up and keep holding it
    sort_ceramic   pick it up (unless already held) and drop it in the ceramic bin (left-most)
    sort_glass     ... glass bin (second from left)
    sort_metal     ... metal bin (third from left)
    sort_plastic   ... plastic bin (right-most)

"Left" is the robot's left (+y). Skills read privileged object state from the simulator, which
is fine for scripted motion planning. Motion does not use the object's material;
knock audio uses it internally to sample a matching RealImpact recording.

Example (run from simulation/):

    python -m knock2see_sim.primitives --object cups/generated/cups/cup_0000/cup.xml \\
        --sequence knock,sort_ceramic --gif-dir ../vis/primitives
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy.spatial.transform import Rotation

# Layout only: importing robosuite here would fix the renderer before --gl is applied.
from .layout import BIN_HEIGHT, MATERIALS, SPAWN_XY, TABLE_TOP_Z, bin_center

# Grip-site orientation with the gripper pointing straight down. It is the reset pose's
# orientation without its small tilt, so skills start without a wrist twist; the fingers
# close along world y.
DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
HOME = np.array([-0.10, 0.0, 1.01])     # grip-site position after reset
OPEN, CLOSED = -1.0, 1.0

GRASP_HEIGHT = 0.025      # preferred grip-site height above the object's bottom
PAD_ABOVE_SITE = 0.0036   # finger-pad centres sit this far above the grip site
PALM_ABOVE_SITE = 0.0345  # the hand's underside sits this far above the grip site
PALM_MARGIN = 0.005       # keep the hand this far above the object's top
MAX_GRASP_WIDTH = 0.072   # pads open to ~7.75 cm; keep ~5 mm clearance
APPROACH_CLEARANCE = 0.06 # gripper hover height above the object's top before descending
CARRY_CLEARANCE = 0.10    # object-bottom height above the table while carrying
KNOCK_LIFT = 0.10         # object-bottom height above the table before the strike
KNOCK_DEPTH = 0.03        # strike target: this far below the table surface
KNOCK_FORCE = 3.0         # N of object-table normal force that counts as an impact
BIN_DROP_CLEARANCE = 0.02 # object-bottom height above the bin walls at release
GRIP_STEPS = 15           # control steps to open or close the fingers
SETTLE_STEPS = 60         # control steps allowed for a released object to come to rest
SETTLED_STEPS = 5         # consecutive in-bin steps (window of 6 samples) that must be still
SETTLE_MOVE = 0.0005      # m: max position spread over the window
SETTLE_TURN = 0.01        # rad: max cube rotation / cup tilt-angle spread over the window
CUP_AXIS_WOBBLE = 0.04    # rad: max spread of a cup's axis direction (a 1 deg wobble is ~0.035)
ORI_TOL = 0.05            # rad; orientation error accepted at a waypoint

POS_SCALE = 0.05          # OSC output_max for position (m per unit action)
ORI_SCALE = 0.5           # OSC output_max for orientation (rad per unit action)


@dataclass
class PrimitiveResult:
    name: str
    success: bool
    message: str
    steps: int
    info: dict = field(default_factory=dict)


class SkillFailure(Exception):
    """A skill could not continue; the message says why."""


def _rotvec(matrix):
    """Axis-angle vector of a rotation matrix."""
    return Rotation.from_matrix(matrix).as_rotvec()


class SkillRunner:
    """Runs the six skills on a ``FrankaTabletop``; keeps the gripper command between skills.

    ``on_step(env)`` is called after every control step (e.g. to record frames). Use
    ``run(name)`` for a ``PrimitiveResult``; the skill methods themselves return a dict of
    details and raise ``SkillFailure``.
    """

    def __init__(self, env, on_step: Optional[Callable] = None):
        self.env = env
        self.on_step = on_step
        self.gripper = CLOSED if env.object_grasped() else OPEN
        self.steps = 0
        site = env.robots[0].gripper["right"].important_sites["grip_site"]
        self.site_id = env.sim.model.site_name2id(site)

    # ----- low-level motion -----

    def eef_pos(self):
        return self.env.sim.data.site_xpos[self.site_id].copy()

    def _orientation_error(self):
        rotation = self.env.sim.data.site_xmat[self.site_id].reshape(3, 3)
        return _rotvec(DOWN @ rotation.T)

    def _step(self, translation, rotation):
        action = np.concatenate([translation, rotation, [self.gripper]])
        self.env.step(action)
        self.steps += 1
        if self.on_step is not None:
            self.on_step(self.env)
        if not np.isfinite(self.env.sim.data.qpos).all():
            raise SkillFailure("simulation became non-finite")

    def _action_towards(self, target, speed):
        error = target - self.eef_pos()
        translation = np.clip(error / POS_SCALE, -speed, speed)
        rotation = np.clip(self._orientation_error() / ORI_SCALE, -1.0, 1.0)
        return translation, rotation, np.linalg.norm(error)

    def move_to(self, target, *, speed=1.0, tol=0.006, max_steps=150, stop=None):
        """Servo the grip site to ``target``, gripper down; returns 'reached' or 'stopped'."""
        target = np.asarray(target, dtype=float)
        for _ in range(max_steps):
            translation, rotation, error = self._action_towards(target, speed)
            if error < tol and np.linalg.norm(self._orientation_error()) < ORI_TOL:
                return "reached"
            self._step(translation, rotation)
            if stop is not None and stop():
                return "stopped"
        raise SkillFailure(f"could not reach {np.round(target, 3).tolist()} "
                           f"(eef at {np.round(self.eef_pos(), 3).tolist()})")

    def actuate(self, value, steps=GRIP_STEPS):
        """Open or close the fingers while holding the current position."""
        self.gripper = value
        hold = self.eef_pos()
        for _ in range(steps):
            translation, rotation, _ = self._action_towards(hold, 1.0)
            self._step(translation, rotation)

    # ----- object helpers -----

    def _object_upright(self):
        w, x, y, z = self.env.object_state()["quaternion_wxyz"]
        # z component of the object's local z axis in the world frame
        return 1 - 2 * (x * x + y * y) > 0.9

    def _holding(self):
        return self.gripper == CLOSED and self.env.object_grasped()

    @property
    def grasp_offset(self):
        """Planned grip-site height above the object's bottom: low, but the hand must clear the top.

        The Panda fingers are short, so on objects taller than ~6 cm the grasp lands near the
        top, where a tapered cup is widest.
        """
        height = self.env.object_height
        return min(max(GRASP_HEIGHT, height - PALM_ABOVE_SITE + PALM_MARGIN), height - 0.005)

    def _eef_z_for_bottom(self, bottom_height):
        """Grip-site z that puts a held object's bottom ``bottom_height`` above the table.

        While holding, the actual grip-site-to-bottom offset is measured, since a manual or
        slipped grasp may differ from the planned one.
        """
        offset = self.grasp_offset
        if self.env.object_grasped():
            if not self._object_upright():
                raise SkillFailure("the held object is not upright")
            offset = self.eef_pos()[2] - self.env.object_bottom_z()
        return TABLE_TOP_Z + bottom_height + offset

    # ----- skills -----

    def pick(self):
        """Grasp the object from where it stands and lift it; no-op if already held."""
        env = self.env
        if not self._object_upright():
            raise SkillFailure("object is not upright; cannot plan a top-down grasp")
        if self._holding():
            return {"picked": False, "already_held": True}
        width = env.object_width_at(self.grasp_offset + PAD_ABOVE_SITE)
        if width > MAX_GRASP_WIDTH:
            raise SkillFailure(f"object is {width * 100:.1f} cm wide at the grasp height; "
                               f"the gripper fits at most {MAX_GRASP_WIDTH * 100:.1f} cm")
        x, y = env.object_state()["position"][:2]
        bottom = env.object_bottom_z()
        hover = bottom + env.object_height + APPROACH_CLEARANCE
        self.actuate(OPEN)
        # Rise in place first, so a low start beside a bin wall does not sweep into it.
        current = self.eef_pos()
        approach_z = max(hover, current[2])
        self.move_to([current[0], current[1], approach_z])
        self.move_to([x, y, approach_z])
        self.move_to([x, y, hover])
        self.move_to([x, y, bottom + self.grasp_offset], speed=0.5, tol=0.004)
        self.actuate(CLOSED)
        self.move_to([x, y, self._eef_z_for_bottom(CARRY_CLEARANCE)], speed=0.6)
        if not env.object_grasped():
            self.actuate(OPEN)
            raise SkillFailure("grasp failed: the object is not between both fingers after lifting")
        return {"picked": True, "already_held": False, "grasp_width_m": float(width)}

    def knock(self):
        info = self.pick()
        # Strike at the spawn point, which is clear table, wherever the object was held.
        transit = self._eef_z_for_bottom(BIN_HEIGHT + CARRY_CLEARANCE)
        self.move_to([*self.eef_pos()[:2], max(transit, self.eef_pos()[2])], speed=0.6)
        x, y = SPAWN_XY
        self.move_to([x, y, transit], speed=0.8)
        self.move_to([x, y, self._eef_z_for_bottom(KNOCK_LIFT)], speed=0.6)
        before = self.env.object_bottom_z()
        forces, start_step = [], self.steps

        def touched():
            forces.append(self.env.object_table_contact_force())
            return forces[-1] > KNOCK_FORCE

        # Full-speed stroke toward a point below the table, stopped by the impact.
        outcome = self.move_to([x, y, self._eef_z_for_bottom(-KNOCK_DEPTH)], speed=1.0,
                               tol=1e-4, max_steps=40, stop=touched)
        if outcome != "stopped":
            raise SkillFailure("knock failed: no object-table impact during the stroke")
        impact_time = float(self.env.sim.data.time)
        stroke_steps = self.steps - start_step
        self.move_to([x, y, self._eef_z_for_bottom(KNOCK_LIFT)], speed=0.6)
        if not self.env.object_grasped():
            raise SkillFailure("object slipped out of the gripper after the knock")
        info.update({
            "audio": self.env.knock_audio(),
            "impact_sim_time_s": impact_time,
            "stroke_steps": stroke_steps,
            "drop_height_m": float(before - TABLE_TOP_Z),
            # Sampled once per control step, so this is not the true transient peak.
            "peak_contact_force_n_sampled": float(max(forces)),
            "knock_xy": [float(x), float(y)],
        })
        return info

    def sort(self, material):
        if material not in MATERIALS:
            raise ValueError(f"unknown material {material!r}")
        info = self.pick()
        transit = self._eef_z_for_bottom(BIN_HEIGHT + CARRY_CLEARANCE)
        x, y = self.eef_pos()[:2]
        bx, by = bin_center(material)
        self.move_to([x, y, max(transit, self.eef_pos()[2])], speed=0.6)
        self.move_to([bx, by, transit], speed=0.8)
        if not self._holding():
            raise SkillFailure("object slipped out during transport")
        # Recompute after the carry: a grasp that slipped needs a higher release point.
        release = self._eef_z_for_bottom(BIN_HEIGHT + BIN_DROP_CLEARANCE)
        self.move_to([bx, by, release], speed=0.5, tol=0.005)
        if not self._holding():
            raise SkillFailure("object slipped out before release")
        if not self._object_upright():
            raise SkillFailure("object tilted before release")
        if self.env.object_bottom_z() <= TABLE_TOP_Z + BIN_HEIGHT:
            raise SkillFailure("object slipped below the bin-wall clearance")
        self.actuate(OPEN)
        self.move_to([bx, by, transit], speed=0.6)
        self.move_to(HOME, speed=0.8, tol=0.01)
        settled = self._wait_until_settled(material)
        landed = self.env.object_bin()
        info.update({"target_bin": material, "landed_bin": landed,
                     "object_position": self.env.object_state()["position"].round(4).tolist()})
        if not settled:
            raise SkillFailure(f"object did not come to rest in the {material} bin "
                               f"(currently in {landed or 'no bin'})")
        return info

    def _wait_until_settled(self, material):
        """Hold home until the object rests in ``material``'s bin; False after SETTLE_STEPS.

        Settled means that over a window of SETTLED_STEPS + 1 consecutive in-bin samples the
        object's position varies by < SETTLE_MOVE and its orientation by < SETTLE_TURN. Pose
        change is used, not instantaneous velocity: resting mesh cups chatter at ~0.25 rad/s
        while moving < 0.1 deg. For axisymmetric cups, spin about their own axis is ignored and
        the axis may wobble within CUP_AXIS_WOBBLE (a released cup can precess at a constant
        ~1 deg tilt for seconds); a cube's full orientation must stay still.
        """
        body = self.env.object_body_id
        data = self.env.sim.data

        def in_target():
            return self.env.object_bin() == material and not self.env.object_grasped()

        def sample():
            return data.body_xpos[body].copy(), data.body_xmat[body].reshape(3, 3).copy()

        window = [sample()] if in_target() else []
        for _ in range(SETTLE_STEPS):
            translation, rotation, _ = self._action_towards(HOME, 1.0)
            self._step(translation, rotation)
            if not in_target():
                window.clear()
                continue
            window = (window + [sample()])[-(SETTLED_STEPS + 1):]
            if len(window) < SETTLED_STEPS + 1:
                continue
            positions = np.stack([p for p, _ in window])
            rotations = [r for _, r in window]
            spread = np.linalg.norm(positions[:, None] - positions[None], axis=-1).max()
            if self.env.object_meta is None:
                still = max(np.linalg.norm(_rotvec(a @ b.T))
                            for a in rotations for b in rotations) < SETTLE_TURN
            else:
                axes = np.stack([r[:, 2] for r in rotations])
                tilts = np.arccos(np.clip(axes[:, 2], -1.0, 1.0))
                wobble = np.arccos(np.clip(axes @ axes.T, -1.0, 1.0)).max()
                still = np.ptp(tilts) < SETTLE_TURN and wobble < CUP_AXIS_WOBBLE
            if spread < SETTLE_MOVE and still:
                return True
        return False

    def run(self, name):
        """Run one skill by name and report the outcome instead of raising."""
        if name not in SKILLS:
            raise ValueError(f"unknown skill {name!r}; choose from {sorted(SKILLS)}")
        start = self.steps
        try:
            info = SKILLS[name](self)
            return PrimitiveResult(name, True, "ok", self.steps - start, info)
        except SkillFailure as exc:
            return PrimitiveResult(name, False, str(exc), self.steps - start)


SKILLS = {"pick": SkillRunner.pick, "knock": SkillRunner.knock}
SKILLS.update({f"sort_{m}": (lambda runner, m=m: runner.sort(m)) for m in MATERIALS})


def main():
    import argparse
    import json
    import os
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Run scripted skills and optionally save GIFs.")
    parser.add_argument("--object", type=Path, help="generated cup.xml; default: a 5 cm cube")
    parser.add_argument("--sequence", default="knock,sort_ceramic",
                        help=f"comma-separated skills from {', '.join(SKILLS)}")
    parser.add_argument("--gif-dir", type=Path, help="save one GIF per skill here")
    parser.add_argument("--camera", default="overview")
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--every", type=int, default=2, help="record every Nth control step")
    parser.add_argument("--gl", choices=["egl", "osmesa"], default="egl")
    args = parser.parse_args()
    if args.every <= 0 or args.size <= 0:
        parser.error("--every and --size must be positive")
    os.environ["MUJOCO_GL"] = args.gl

    from . import make_env
    env = make_env(camera_obs=False, offscreen_render=args.gif_dir is not None,
                   object_xml=args.object)
    env.ignore_done = True
    env.reset()
    frames = []

    def record(env):
        if len(frames) == 0 or runner.steps % args.every == 0:
            frames.append(env.sim.render(width=args.size, height=args.size,
                                         camera_name=args.camera)[::-1].copy())

    runner = SkillRunner(env, on_step=record if args.gif_dir else None)
    results = []
    try:
        for name in [s.strip() for s in args.sequence.split(",") if s.strip()]:
            frames.clear()
            result = runner.run(name)
            results.append(result.__dict__)
            if args.gif_dir and frames:
                from PIL import Image
                args.gif_dir.mkdir(parents=True, exist_ok=True)
                images = [Image.fromarray(f) for f in frames]
                path = args.gif_dir / f"{len(results):02d}_{name}.gif"
                images[0].save(path, save_all=True, append_images=images[1:],
                               duration=int(1000 * env.control_timestep * args.every), loop=0)
                result.info["gif"] = str(path)
            if not result.success:
                break
    finally:
        env.close()
    print(json.dumps({"object": str(args.object) if args.object else "cube",
                      "material": env.object_material, "results": results}, indent=2))


if __name__ == "__main__":
    main()

"""Tabletop scene: one object at a fixed spawn point and four material bins."""

import json
from pathlib import Path

import numpy as np
from robosuite.controllers import load_composite_controller_config
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject, MujocoXMLObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import new_body, new_geom

from .layout import (BIN_FLOOR, BIN_HEIGHT, BIN_INNER, BIN_WALL, CUBE_HALF, MATERIALS,
                     SPAWN_XY, TABLE_TOP_Z, bin_center)


def _cup_object(name, xml_path):
    """A generated cup (see cups/), built the same way as cups/cup_object.CupObject."""
    return MujocoXMLObject(str(xml_path), name=name, joints=[dict(type="free", damping="0.0005")],
                           obj_type="all", duplicate_collision_geoms=True)


class FrankaTabletop(ManipulationEnv):
    """One Panda, one object at a fixed spawn point, four static bins, and 7-D actions.

    ``object_xml`` is a generated cup's ``cup.xml`` (its ``meta.json`` supplies the material
    and dimensions). Without it a neutral 5 cm cube with no material is used. Material is task
    metadata, not a physical acoustic model. No reward or task success is defined; the scripted
    skills live in ``knock2see_sim.primitives``.
    """

    def __init__(self, seed=7, camera_obs=True, render=False, image_size=256,
                 horizon=500, control_freq=20, offscreen_render=False, object_xml=None):
        if image_size <= 0 or horizon <= 0 or control_freq <= 0:
            raise ValueError("image_size, horizon, and control_freq must be positive")
        self.audio_seed = seed
        self._audio_feedback = None
        self.table_offset = np.array([0.0, 0.0, TABLE_TOP_Z])
        self.table_full_size = (0.8, 0.8, 0.05)
        self.object_xml = None if object_xml is None else Path(object_xml).resolve()
        if self.object_xml is None:
            self.object_meta = None
            self.object_material = None
        else:
            self.object_meta = json.loads((self.object_xml.parent / "meta.json").read_text())
            self.object_material = self.object_meta["material"]
        config = load_composite_controller_config(robot="Panda")
        # Explicitly select Cartesian position + orientation control for Panda.
        from robosuite.controllers import load_part_controller_config
        config["body_parts"]["right"] = load_part_controller_config(default_controller="OSC_POSE")
        config["body_parts"]["right"]["gripper"] = {"type": "GRIP"}
        config["body_parts"] = {"right": config["body_parts"]["right"]}
        super().__init__(
            robots="Panda", controller_configs=config,
            initialization_noise=None, gripper_types="default",
            has_renderer=render, has_offscreen_renderer=camera_obs or offscreen_render,
            use_camera_obs=camera_obs, camera_names=["agentview", "robot0_eye_in_hand"],
            camera_heights=image_size, camera_widths=image_size,
            control_freq=control_freq, horizon=horizon, hard_reset=False, seed=seed,
        )

    def _load_model(self):
        super()._load_model()
        robot = self.robots[0].robot_model
        robot.set_base_xpos(robot.base_xpos_offset["table"](self.table_full_size[0]))
        # Fixed wrist-mounted camera extrinsics, calibrated for the home pose and
        # the task's fixed spawn area. Offset the lens clear of the palm and tilt
        # it toward the cup. No object pose/material is used to aim it at runtime;
        # it remains attached to the wrist and moves with the robot.
        wrist_camera = robot.worldbody.find(
            f".//camera[@name='{robot.naming_prefix}eye_in_hand']")
        if wrist_camera is None:
            raise RuntimeError("Panda wrist camera is missing")
        wrist_camera.set("pos", "0.069 0 0.032")
        wrist_camera.set("quat", "0.20017163 0.67803252 0.67833484 0.20016261")
        wrist_camera.set("fovy", "60")
        arena = TableArena(table_full_size=self.table_full_size, table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])
        # A wide view for the browser, separate from the task observation cameras.
        from robosuite.utils.transform_utils import mat2quat
        eye = np.array([1.1, -1.25, 1.65])
        backward = eye - np.array([-0.2, 0, 0.85])
        backward /= np.linalg.norm(backward)
        right = np.cross([0, 0, 1], backward)
        right /= np.linalg.norm(right)
        up = np.cross(backward, right)
        quat = mat2quat(np.column_stack([right, up, backward]))
        arena.set_camera(camera_name="overview", pos=eye, quat=quat[[3, 0, 1, 2]])
        for material in MATERIALS:
            arena.worldbody.append(self._bin_body(material))
        if self.object_xml is None:
            self.object = BoxObject(name="object", size=[CUBE_HALF] * 3,
                                    rgba=[0.55, 0.60, 0.65, 1], density=500)
        else:
            self.object = _cup_object("object", self.object_xml)
        self.model = ManipulationTask(
            mujoco_arena=arena, mujoco_robots=[robot], mujoco_objects=[self.object],
        )

    @staticmethod
    def _bin_body(material):
        """Static open box: a floor and four walls, welded to the world.

        The geoms are in group 1 (robosuite's visual group, which the renderers show) and keep
        the default contype/conaffinity, so the same geoms also collide.
        """
        x, y = bin_center(material)
        body = new_body(name=f"bin_{material}", pos=(x, y, TABLE_TOP_Z))
        half_in, t, h = BIN_INNER / 2, BIN_WALL / 2, BIN_HEIGHT / 2
        half_out = half_in + BIN_WALL
        rgba = (0.72, 0.62, 0.48, 1)
        body.append(new_geom(name=f"bin_{material}_floor", type="box",
                             size=(half_out, half_out, BIN_FLOOR / 2), pos=(0, 0, BIN_FLOOR / 2),
                             rgba=rgba, group=1))
        walls = {"px": ((half_in + t, 0, h), (t, half_out, h)),
                 "nx": ((-half_in - t, 0, h), (t, half_out, h)),
                 "py": ((0, half_in + t, h), (half_in, t, h)),
                 "ny": ((0, -half_in - t, h), (half_in, t, h))}
        for side, (pos, size) in walls.items():
            body.append(new_geom(name=f"bin_{material}_wall_{side}", type="box",
                                 size=size, pos=pos, rgba=rgba, group=1))
        return body

    def _setup_references(self):
        super()._setup_references()
        self.object_body_id = self.sim.model.body_name2id(self.object.root_body)
        self.object_geom_ids = {self.sim.model.geom_name2id(name)
                                for name in self.object.contact_geoms}
        self.table_geom_ids = {self.sim.model.geom_name2id("table_collision")}

    def _reset_internal(self):
        super()._reset_internal()
        # Every episode starts with the object upright at the same spawn point.
        z = TABLE_TOP_Z + 0.001 + (CUBE_HALF if self.object_xml is None else 0.0)
        self.sim.data.set_joint_qpos(self.object.joints[0],
                                     np.array([SPAWN_XY[0], SPAWN_XY[1], z, 1, 0, 0, 0]))

    def reset(self, seed=None):
        """Reset; the seed is kept for API compatibility (the layout is fixed)."""
        self._audio_feedback = None
        if seed is not None:
            self.audio_seed = seed
            self.rng = np.random.default_rng(seed)
        return super().reset()

    def knock_audio(self):
        """Attach audio to a completed knock without changing its physical outcome."""
        if self.object_material is None:
            return {"status": "unavailable", "message": "Choose a material-labelled cup for audio feedback"}
        try:
            from .audio_feedback import AudioFeedback
            if self._audio_feedback is None:
                self._audio_feedback = AudioFeedback(seed=self.audio_seed)
            return self._audio_feedback.sample(self.object_material)
        except (OSError, ValueError, KeyError) as exc:
            return {"status": "unavailable", "message": str(exc)}

    def reward(self, action=None):
        return 0.0

    def _check_success(self):
        return False

    # ----- object geometry and privileged state, for scripted skills and checks -----

    @property
    def object_height(self):
        if self.object_meta is None:
            return 2 * CUBE_HALF
        return self.object_meta["dimensions_m"]["height"]

    def object_width_at(self, height):
        """Object width (m) across the gripper fingers at ``height`` above its bottom."""
        if self.object_meta is None:
            return 2 * CUBE_HALF
        d = self.object_meta["dimensions_m"]
        fraction = np.clip(height / d["height"], 0.0, 1.0)
        return 2 * (d["bottom_radius"] + (d["top_radius"] - d["bottom_radius"]) * fraction)

    def object_bottom_z(self):
        """Lowest world z of the object in its current pose (conservative for tilted cups)."""
        low, _ = self.object_bounds()
        return float(low[2])

    def object_state(self):
        return {"position": self.sim.data.body_xpos[self.object_body_id].copy(),
                "quaternion_wxyz": self.sim.data.body_xquat[self.object_body_id].copy()}

    def object_states(self):
        """Kept for callers of the earlier multi-object API."""
        return {self.object.name: self.object_state()}

    def object_bounds(self):
        """Conservative world-frame bounding box (low, high) of the object, in any pose."""
        position = self.sim.data.body_xpos[self.object_body_id]
        rotation = self.sim.data.body_xmat[self.object_body_id].reshape(3, 3)
        if self.object_meta is None:
            extent = np.abs(rotation) @ np.full(3, CUBE_HALF)
            return position - extent, position + extent
        d = self.object_meta["dimensions_m"]
        axis = rotation[:, 2]
        # A circle of radius r with normal ``axis`` extends r * sqrt(1 - axis_i^2) along axis i.
        radial = np.sqrt(np.maximum(0.0, 1.0 - axis * axis))
        centres = np.stack([position, position + d["height"] * axis])
        extent = np.array([d["bottom_radius"], d["top_radius"]])[:, None] * radial
        return (centres - extent).min(axis=0), (centres + extent).max(axis=0)

    def object_bin(self):
        """Material of the bin the object rests in, else None.

        The object's whole footprint must lie inside the bin's inner walls and it must touch
        that bin's floor, so a cup balanced on a wall or still falling does not count.
        """
        low, high = self.object_bounds()
        if low[2] < TABLE_TOP_Z + BIN_FLOOR - 0.003:
            return None
        half = BIN_INNER / 2 + 0.001
        for material in MATERIALS:
            centre = bin_center(material)
            inside = np.all(low[:2] >= centre - half) and np.all(high[:2] <= centre + half)
            if inside and self.check_contact(self.object.contact_geoms, f"bin_{material}_floor"):
                return material
        return None

    def object_grasped(self):
        gripper = self.robots[0].gripper["right"]
        return self._check_grasp(gripper=gripper, object_geoms=self.object)

    def object_table_contact_force(self):
        """Total normal force (N) between the object and the table top right now."""
        import mujoco
        total, wrench = 0.0, np.zeros(6)
        data = self.sim.data
        for i in range(data.ncon):
            contact = data.contact[i]
            pair = {contact.geom1, contact.geom2}
            if pair & self.object_geom_ids and pair & self.table_geom_ids:
                mujoco.mj_contactForce(self.sim.model._model, data._data, i, wrench)
                total += abs(wrench[0])
        return total

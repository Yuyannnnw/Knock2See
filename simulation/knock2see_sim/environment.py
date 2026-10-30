"""Tabletop scene foundation; material recognition and skills are separate layers."""

import numpy as np
from robosuite.controllers import load_composite_controller_config
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask


MATERIALS = ("ceramic", "glass", "metal", "plastic")


class FrankaTabletop(ManipulationEnv):
    """One Panda, four neutral cubes, RGB cameras, and seven-dimensional actions.

    Material identity is private task metadata, not a physical acoustic model.
    All cubes deliberately share appearance and dynamics in this scene prototype.
    No reward or task success is defined until the task/skill layer is added.
    """

    def __init__(self, seed=7, camera_obs=True, render=False, image_size=256,
                 horizon=500, control_freq=20, offscreen_render=False):
        if image_size <= 0 or horizon <= 0 or control_freq <= 0:
            raise ValueError("image_size, horizon, and control_freq must be positive")
        self.table_offset = np.array([0.0, 0.0, 0.8])
        self.table_full_size = (0.8, 0.8, 0.05)
        self.object_materials = dict(zip((f"object_{i}" for i in range(4)), MATERIALS))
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
        self.objects = [
            BoxObject(name=name, size=[0.025, 0.025, 0.025],
                      rgba=[0.55, 0.60, 0.65, 1], density=500)
            for name in self.object_materials
        ]
        self.model = ManipulationTask(
            mujoco_arena=arena, mujoco_robots=[robot], mujoco_objects=self.objects,
        )

    def _setup_references(self):
        super()._setup_references()
        self.object_body_ids = {
            obj.name: self.sim.model.body_name2id(obj.root_body) for obj in self.objects
        }

    def _reset_internal(self):
        super()._reset_internal()
        if not self.deterministic_reset:
            # Shuffle slots to avoid a fixed material-to-position mapping.
            slots = np.array([[-0.08, -0.12], [-0.08, 0.12], [0.12, -0.12], [0.12, 0.12]])
            self.rng.shuffle(slots)
            for obj, xy in zip(self.objects, slots):
                xy = xy + self.rng.uniform(-0.025, 0.025, size=2)
                angle = self.rng.uniform(-np.pi, np.pi)
                self.sim.data.set_joint_qpos(obj.joints[0], np.array([
                    xy[0], xy[1], 0.83, np.cos(angle / 2), 0, 0, np.sin(angle / 2),
                ]))

    def reset(self, seed=None):
        """Reset; supplying a seed repeats object placement without global RNG changes."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        return super().reset()

    def reward(self, action=None):
        return 0.0

    def _check_success(self):
        return False

    def object_states(self):
        """Privileged poses for scripted controllers/debugging, outside observations."""
        return {
            name: {"position": self.sim.data.body_xpos[body_id].copy(),
                   "quaternion_wxyz": self.sim.data.body_xquat[body_id].copy()}
            for name, body_id in self.object_body_ids.items()
        }

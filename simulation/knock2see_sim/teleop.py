"""Interactive keyboard control in a native MuJoCo window."""

import argparse
import os
from queue import Empty, SimpleQueue
import sys
import time


HELP = """
Click the simulation window to focus it. Each key press nudges the arm:
  W / S       +X / -X (robot-base frame)
  A / D       +Y / -Y
  E / Q       +Z / -Z (up / down)
  I / K       + / - rotation about X
  J / L       + / - rotation about Y
  U / O       + / - rotation about Z
  G           toggle gripper open / closed
  R           reset scene
  Escape      quit
Mouse: left drag rotates the view; right drag pans; scroll zooms.
Hold a movement key for repeated nudges (keyboard repeat rate applies).
"""

MOVES = {
    "W": (0, 1), "S": (0, -1), "A": (1, 1), "D": (1, -1),
    "E": (2, 1), "Q": (2, -1), "I": (3, 1), "K": (3, -1),
    "J": (4, 1), "L": (4, -1), "U": (5, 1), "O": (5, -1),
}


def command_for_key(key, speed):
    """Decode GLFW key codes without importing a renderer or simulator."""
    if key == 256:
        return "quit", None
    char = chr(key).upper() if 0 <= key < 128 else ""
    if char in MOVES:
        axis, direction = MOVES[char]
        return "move", (axis, direction * speed)
    return {"G": ("gripper", None), "R": ("reset", None)}.get(char, ("ignore", None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--speed", type=float, default=0.2,
                        help="normalized nudge size, >0 and <=1 (default: 0.2)")
    args = parser.parse_args()
    if not 0 < args.speed <= 1:
        parser.error("--speed must be >0 and <=1")
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        parser.error("No DISPLAY available. Run on a desktop, or connect using ssh -Y "
                     "with a local X server. A VS Code SSH terminal alone cannot show this window.")
    os.environ["MUJOCO_GL"] = "glfw"
    import mujoco.viewer
    import numpy as np
    from . import make_env

    # Own the passive viewer so its key callback controls the arm directly.
    env = make_env(camera_obs=False, render=False, seed=args.seed)
    env.ignore_done = True
    keys = SimpleQueue()
    gripper = -1.0
    try:
        env.reset(seed=args.seed)
        with mujoco.viewer.launch_passive(
            env.sim.model._model, env.sim.data._data, key_callback=keys.put,
            show_left_ui=False, show_right_ui=False,
        ) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = [-0.15, 0, 0.9]
                viewer.cam.distance = 1.8
                viewer.cam.azimuth = 135
                viewer.cam.elevation = -25
                viewer.opt.geomgroup[0] = 0
            print(HELP, flush=True)
            while viewer.is_running():
                started = time.monotonic()
                action = np.zeros(env.action_dim)
                reset = False
                # Apply one queued key per control step, preserving tap/hold input.
                try:
                    command, value = command_for_key(keys.get_nowait(), args.speed)
                except Empty:
                    command, value = "ignore", None
                if command == "quit":
                    break
                if command == "move":
                    axis, amount = value
                    action[axis] = amount
                elif command == "gripper":
                    gripper *= -1
                elif command == "reset":
                    reset = True
                    gripper = -1.0
                    while not keys.empty():
                        keys.get_nowait()
                action[-1] = gripper
                with viewer.lock():
                    if reset:
                        env.reset(seed=args.seed)
                    else:
                        env.step(action)
                viewer.sync()
                time.sleep(max(0, 1 / env.control_freq - (time.monotonic() - started)))
    finally:
        env.close()


if __name__ == "__main__":
    main()

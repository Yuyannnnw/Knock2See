# Franka tabletop simulation

A robosuite/MuJoCo environment with a Franka Panda, parallel-jaw gripper,
80 × 80 cm table, four movable cubes, and live browser controls.

**Working:** manual movement, cameras, gripper control, pause/reset, and telemetry.

**Planned:** automated grab/knock/sort skills, impact detection, audio feedback, and VLM integration.

## 1. Setup

From the repository root; skip `cd simulation` if already in that directory:

```bash
cd simulation
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

All remaining Python commands run from `simulation/`.

- **Tested:** Linux, Python 3.9, EGL rendering.
- **Pinned:** robosuite 1.5.1, MuJoCo 3.3.0; see [pyproject.toml](pyproject.toml).
- **macOS/Windows:** not verified; browser rendering may need backend changes.
- Keep this environment separate from `audio/.venv` because their NumPy pins differ.

## 2. Open the browser console

```bash
.venv/bin/python -m knock2see_sim.server
```

Keep the terminal running. Stop the server with **Ctrl+C**.

| Where the server runs | How to open the console |
| --- | --- |
| Your local computer | Open **http://127.0.0.1:8765** directly. No SSH or forwarding. |
| Remote server via VS Code SSH | Open **Ports → Forward a Port → 8765**, then open the displayed local address. Keep visibility private. |
| Remote server via plain SSH | Run the tunnel command below on your computer, then open **http://127.0.0.1:8765**. |

```bash
ssh -N -L 8765:127.0.0.1:8765 USER@HOST
```

No desktop display or X forwarding is needed. The server listens only on
`127.0.0.1`, has no authentication, and is intended for local/private-tunnel use.
All tabs share one simulation.

Useful options:

```bash
# Different port; open or forward 8766 instead
.venv/bin/python -m knock2see_sim.server --port 8766

# Lower rendering load (defaults: 640 px, up to 10 frames/s)
.venv/bin/python -m knock2see_sim.server --size 480 --fps 8
```

### Controls

Hold a button or movement key; release to hold position. Select **Overview**,
**Tabletop**, or **Wrist** from the camera menu.

| Action | Browser control |
| --- | --- |
| Move along X / Y / Z | **W/S**, **A/D**, **E/Q** |
| Rotate about X / Y / Z | **I/K**, **J/L**, **U/O** |
| Open/close gripper | **G** or buttons |
| Stop movement | **Space** or Stop motion |
| Freeze/unfreeze physics | Pause / Resume |
| Restart scene | Reset scene |

Axes follow the robot base. Adjust movement speed with the slider.
Commands expire after **300 ms** without renewal, so disconnected tabs cannot
keep commanding motion. Stop holds the arm while physics continues; Pause
freezes time. Reset repeats the startup seed, opens the gripper, and preserves
pause state.

## Native desktop control

For manual control in a native window instead of the browser:

```bash
# LOCAL DESKTOP ONLY: manually control the arm in a native window
# Requires a display; does not work in a normal VS Code SSH terminal.
.venv/bin/python -m knock2see_sim.teleop
```

Native teleoperation uses the same movement/gripper keys as the browser,
plus **R** to reset and **Escape** to exit. Click the window to focus it;
mouse drag/scroll controls the view. Use `--speed 0.1` for smaller nudges.
On macOS, the passive viewer requires `mjpython` instead of `python`.

## Next steps

1. Implement reach/grasp/place skills and valid knock detection.
2. Connect knocks to the [frozen audio teacher](../audio/README.md), saving clip IDs and probabilities.
3. Add sorting bins and VLM skill dispatch with explicit manual/policy control ownership.
4. Add varied visual assets and held-out objects for training and evaluation.
   Procedural cups in four materials: [cups/README.md](cups/README.md).

The planned sampler draws from the struck material's [RealImpact recordings](../audio/data/realimpact/README.md).
That pool includes teacher training clips; use separate evaluation pools for
generalization claims. Material-only sampling does not model strike-dependent acoustics.

## Citations

If using this simulation in research, cite its underlying framework and physics engine:

- Zhu et al. **robosuite: A Modular Simulation Framework and Benchmark for Robot Learning.**
  arXiv:2009.12293, 2020. [Paper](https://arxiv.org/abs/2009.12293) ·
  [Official BibTeX](https://github.com/ARISE-Initiative/robosuite#citation).
- Todorov, Erez, and Tassa. **MuJoCo: A physics engine for model-based control.**
  IEEE/RSJ IROS, 2012, pp. 5026–5033. [Paper](https://doi.org/10.1109/IROS.2012.6386109) ·
  [Official BibTeX](https://github.com/google-deepmind/mujoco#citation).

For work using the audio recording pool, also see the
[RealImpact citation](../audio/data/realimpact/README.md#citation).


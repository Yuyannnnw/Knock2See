# Franka tabletop simulation

A robosuite/MuJoCo environment with a Franka Panda, parallel-jaw gripper,
80 × 80 cm table, one object at a fixed spawn point, four material bins, and live browser controls.

**Working:** scripted KNOCK and SORT skills, manual movement, cameras, gripper control,
pause/reset, and telemetry.

**Planned:** audio feedback and VLM integration.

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

## Scene layout and scripted skills

Every episode starts with one object upright at the same spawn point, (x, y) = (-0.15, 0) m.
Four open bins (15 cm inside, 6 cm walls) stand in one row in front of the robot at x = 0.10 m.
Seen from the robot, left to right: **ceramic, glass, metal, plastic** (y = 0.27, 0.09,
-0.09, -0.27 m; the robot's left is +y). In the default overview camera the row appears
reversed, with ceramic at the far end. Layout constants are in
[layout.py](knock2see_sim/layout.py).

Pass a generated cup with `make_env(object_xml="cups/generated/cups/cup_0000/cup.xml")`; its
`meta.json` gives `env.object_material`. Without `object_xml` the object is a 5 cm cube.

[primitives.py](knock2see_sim/primitives.py) provides five scripted skills:

| Skill | What it does |
| --- | --- |
| `knock` | Picks the object up (unless already held), carries it to the spawn point, strikes it on the table from about 10 cm, lifts it back up, and **keeps holding it** |
| `sort_ceramic` / `sort_glass` / `sort_metal` / `sort_plastic` | Picks the object up (unless already held), drops it in that bin, returns home, and succeeds only once the object rests in that bin |

So `knock` followed by any `sort_*` runs without regrasping. `runner.run(name)` returns a
`PrimitiveResult` with `success`, a failure `message`, the step count, and details: the landed
bin for sorts; impact time, drop height and a control-rate sample of the contact force for
knocks. The skill methods themselves (`runner.knock()`, `runner.sort("glass")`) return the
details dict and raise `SkillFailure`. Skills use privileged object pose, never the material.

```bash
# Run skills from simulation/; GIFs are optional
.venv/bin/python -m knock2see_sim.primitives \
  --object cups/generated/cups/cup_0003/cup.xml \
  --sequence knock,sort_glass --gif-dir ../vis/primitives
```

```python
from knock2see_sim import make_env
from knock2see_sim.primitives import SkillRunner

env = make_env(camera_obs=False, object_xml="cups/generated/cups/cup_0003/cup.xml")
env.ignore_done = True
env.reset()
runner = SkillRunner(env)
print(runner.run("knock"), runner.run("sort_glass"))
```

**Grasp limit.** The gripper is top-down and its fingers are short: the hand meets the
object's top 3.45 cm above the fingertip grip point, so on cups the grasp lands near the rim,
where they are widest. The fingers open to about 7.75 cm; skills refuse objects wider than
7.2 cm at the grasp height. The cup generator's base shape is sized so every generated cup
fits (at most ~7.0 cm at scale 1.2); wider objects fail with a clear message before moving.

## Next steps

1. Connect knocks to the [frozen audio teacher](../audio/README.md), saving clip IDs and probabilities.
2. Add VLM skill dispatch with explicit manual/policy control ownership.
3. Add varied visual assets and held-out objects for training and evaluation.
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


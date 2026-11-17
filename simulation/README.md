# Franka tabletop simulation

A robosuite/MuJoCo environment with a Franka Panda, parallel-jaw gripper,
80 × 80 cm table, one object at a fixed spawn point, four material bins, and live browser controls.

**Working:** browser and CLI PICK, KNOCK and SORT skills, material-matched audio feedback, cameras, native manual control,
pause/reset, and telemetry.

**Also working:** managed Python/CLI episodes with filtered observations, evaluation,
and private logs.

**Stage 1 VLM:** [frozen scoring and iterative knocking](../vlm/README.md), with
the wrist camera as the VLM demo's default input. The wrist camera has a fixed
offset/tilt that shows the cup at reset without the palm obscuring it. The browser
overview remains available. Real pretrained VLM inference remains unverified.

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

Use **Pick up**, **Knock**, or one of the four **Sort** buttons. These call the same
`SkillRunner.run(name)` implementation as Python and the CLI. Knock and Sort automatically
pick up an object if needed. Live frames, step counts, and the complete `PrimitiveResult`
(name, success, message, steps, info) appear in the console.

Only one skill can run at a time, across all tabs. **Stop skill** (or Space outside form
controls) cancels at the next control-step boundary and holds the current gripper command.
**Pause** cancels and freezes physics; Resume does not restart the cancelled skill.
**Reset scene** cancels, restores the object, opens the gripper, and preserves pause state.
Camera switching remains available during skills. Leaving the tab does not cancel a skill.

Choose **Cup to pick up** in the browser: startup generates twelve cups (three per material)
using the same generator and environment as the Python/CLI skills. The first ceramic cup
is selected initially. Switching cups resets the scene, opens the gripper, clears the previous
skill result, and preserves the camera and pause state. Stop any running skill before switching.
All tabs share the selection; no server restart is needed.

Browser assets live in `cups/generated/browser/`. Existing cups in `cups/generated/cups/`
are also listed with a **(dataset)** suffix (discovered at server startup). A custom `--object`
is included in the selector too. Use `--cube` to start with the original cube. To use a
specific cup from your dataset, generate assets first, then pass the same `--object` path accepted by the skills CLI:

```bash
.venv/bin/python cups/make_cups.py --per-material 3 --seed 0
.venv/bin/python -m knock2see_sim.server --object cups/generated/cups/cup_0003/cup.xml
```

The browser sends `POST /api/command` with, for example,
`{"command":"skill","name":"knock"}`. `GET /api/state` includes `skill`,
`skill_steps`, and `skill_result`, plus `cups` and `selected_cup`. Send
`{"command":"select_cup","cup_id":"browser:cup_0004"}` to load a catalog entry.
Manual movement remains available through native
teleoperation and the existing HTTP API; the browser focuses on skills.

## Native desktop control

For manual control in a native window instead of the browser:

```bash
# LOCAL DESKTOP ONLY: manually control the arm in a native window
# Requires a display; does not work in a normal VS Code SSH terminal.
.venv/bin/python -m knock2see_sim.teleop
```

Native teleoperation uses **W/S**, **A/D**, **E/Q** for translation, **I/K**,
**J/L**, **U/O** for rotation, **G** for the gripper, **R** to reset and **Escape**
to exit. Movement uses key-press nudges; releasing the key stops further nudges. Click the window to focus it;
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

[primitives.py](knock2see_sim/primitives.py) provides six scripted skills:

| Skill | What it does |
| --- | --- |
| `pick` | Grasps and lifts the object; skips if already held |
| `knock` | Picks the object up (unless already held), carries it to the spawn point, strikes it on the table from about 10 cm, lifts it back up, and **keeps holding it** |
| `sort_ceramic` / `sort_glass` / `sort_metal` / `sort_plastic` | Picks the object up (unless already held), drops it in that bin, returns home, and succeeds only once the object rests in that bin |

So `knock` followed by any `sort_*` runs without regrasping. `runner.run(name)` returns a
`PrimitiveResult` with `success`, a failure `message`, the step count, and details: the landed
bin for sorts; impact time, drop height and a control-rate sample of the contact force for
knocks. The skill methods themselves (`runner.knock()`, `runner.sort("glass")`) return the
details dict and raise `SkillFailure`. Motion planning uses privileged object pose,
not the material label. The audio sampler uses the true material internally to select
a recording; the chosen sort destination is supplied by the caller.

```bash
# Generate the dataset first; GIFs are optional
.venv/bin/python cups/make_cups.py --per-material 3 --seed 0
.venv/bin/python -m knock2see_sim.primitives \
  --object cups/generated/cups/cup_0003/cup.xml \
  --sequence knock,sort_glass --gif-dir ../vis/primitives
```

```python
from knock2see_sim import make_env
from knock2see_sim.primitives import SkillRunner

env = make_env(camera_obs=False, object_xml="cups/generated/cups/cup_0003/cup.xml")
env.ignore_done = True
try:
    env.reset()
    runner = SkillRunner(env)
    print(runner.run("knock"), runner.run("sort_glass"))
finally:
    env.close()
```

**Grasp limit.** The gripper is top-down and its fingers are short: the hand meets the
object's top 3.45 cm above the fingertip grip point, so on cups the grasp lands near the rim,
where they are widest. The fingers open to about 7.75 cm; skills refuse objects wider than
7.2 cm at the grasp height. The cup generator's base shape is sized so every generated cup
fits (at most ~7.0 cm at scale 1.2); wider objects fail with a clear message before moving.

## Knock audio feedback

A successful knock samples **uniformly with replacement** from all 2,000 RealImpact
recordings matching the cup's material, including train, valid, and test. The same
`SkillRunner` behavior applies in Python, CLI, and browser. Failed/cancelled knocks do not
produce feedback. The unlabelled cube reports audio as unavailable.

`PrimitiveResult.info["audio"]` includes `status`, `clip_id` (relative to
`audio/data/realimpact`), `split`, `source_object`, the four `probabilities`, predicted
`label`, confidence, entropy, margin, and provenance. Each knock makes a new draw;
repeats are possible. Resetting the episode restarts the sequence from the environment seed.

The browser shows probabilities and plays the recording after knock completion. If autoplay
is blocked, press Play on the audio control. Playback is a mono PCM preview peak-normalized
to 0.5; original FLOAT WAVs and teacher inputs are unchanged. The latest feedback remains
visible through sorting and clears on a new knock, reset, or cup change. `GET /api/audio/<audio_id>`
serves only the current recording; `/api/state` includes `audio`.

Probabilities are the **saved frozen-teacher predictions** in
`audio/artifacts/full_database_audit/predictions.csv`, not new live inference. The sampler
checks checkpoint and manifest hashes against the audit and validates the selected waveform
hash. This avoids mixing the audio and simulation environments. Missing/stale assets produce
`audio.status="unavailable"` with a message while preserving the physical skill outcome.
Keep the repository's `audio/` data and artifacts alongside `simulation/`.

## Unified Python episodes

[`Knock2SeeEnv`](knock2see_sim/episode.py) wraps the existing simulator and skills with
policy-safe RGB/audio observations, reset/step tuples, action limits, private evaluation,
and JSONL/image logs. See [EPISODES.md](EPISODES.md) for the API and failure semantics.
The browser remains a debugging console; its raw state is not a policy observation.
It does not use `Knock2SeeEnv`, enforce episode action limits, compute episode evaluation,
or write episode logs. Python/CLI episodes run in a separate simulator instance.

Run a scripted episode for one cup per material (no VLM):

```bash
.venv/bin/python -m knock2see_sim.demo_episode --all-materials
```

## Next steps

1. Connect VLM action selection to the unified episode interface.
2. Define held-out visual/audio pools and pseudo-label acceptance criteria.
3. Add varied visual assets and held-out objects for training and evaluation.
   Procedural cups in four materials: [cups/README.md](cups/README.md).

The sampler draws from the struck material's [RealImpact recordings](../audio/data/realimpact/README.md).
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


## Checks

From `simulation/`, run the fast audio, episode, and command tests with:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Set `KNOCK2SEE_LIVE_TEST=1` to also exercise pickup, knock, all four sorts, and
Stop/Pause/Reset cancellation with real MuJoCo physics and EGL rendering. Set
`KNOCK2SEE_TEST_OBJECT` to a generated `cup.xml` to run these checks with a cup.
For browser testing, run `.venv/bin/python -m pip install playwright`, start a fresh console,
and run `KNOCK2SEE_BROWSER_TEST=1 .venv/bin/python -m unittest discover -s tests -p test_browser_skills.py -v`.
The browser test uses system Chrome (`CHROME_PATH` overrides its path); set
`KNOCK2SEE_TEST_URL` if the server is not at `http://127.0.0.1:8765`.

Set `KNOCK2SEE_EPISODE_TEST=1` to include real episode replay, pre-knock image,
and vision-only interface checks. These tests need MuJoCo and EGL.

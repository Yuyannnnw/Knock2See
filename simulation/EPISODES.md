# Unified material-sorting episodes

`Knock2SeeEnv` reuses `FrankaTabletop`, the shared cup catalog, `SkillRunner`, and
existing frozen-teacher audio feedback. It follows Gymnasium's reset/step tuple
conventions without adding Gymnasium, spaces, RL infrastructure, or model inference.

## Run the demonstration

From `simulation/`, using the environment in [README.md](README.md):

```bash
# Reset → RGB → pick → knock → audio probabilities → sort → evaluation
.venv/bin/python -m knock2see_sim.demo_episode --all-materials

# Specific cup, camera, seed, and output directory
.venv/bin/python -m knock2see_sim.demo_episode \
  --cup-id browser:cup_0004 --seed 42 --camera overview --size 256 \
  --log-dir artifacts/my_episodes
```

`--all-materials` selects `cup_0000`, `cup_0003`, `cup_0006`, and `cup_0009` and uses
successive episode seeds. `--cup-ids ID ...` runs another explicit selection.
With no cup argument, the seed determines the sampled cup. The controller selects
the sorting bin solely from the public audio probabilities. Ground truth is read
only afterwards for evaluation. A teacher mistake is a valid classification outcome;
the script exits nonzero only when the execution pipeline is incomplete.

## Python API

```python
from knock2see_sim import Knock2SeeEnv

with Knock2SeeEnv(max_actions=6, image_size=256,
                 log_dir="artifacts/episodes") as env:
    obs, info = env.reset(seed=42, cup_id="browser:cup_0004")
    initial_rgb = obs["rgb"]
    for action in ("pick", "knock"):
        obs, reward, terminated, truncated, info = env.step(action)
        if not obs["last_action_success"] or terminated or truncated:
            break
    if not terminated and not truncated and obs["audio_probabilities"] is not None:
        predicted = max(obs["audio_probabilities"], key=obs["audio_probabilities"].get)
        obs, reward, terminated, truncated, info = env.step(f"sort_{predicted}")
    else:
        env.abort()
    result = env.get_episode_result()  # evaluator only; never pass this to a VLM
```

EGL is the default renderer. Set `MUJOCO_GL` before the first reset to choose an
alternative; the demo also accepts `--gl osmesa`. Use one owning thread per wrapper.
All actions execute synchronously. Only reset and action boundaries render images;
there is no real-time sleep, video recording, or per-physics-step rendering.

`cup_catalog={"my_private_id": Path(".../cup.xml")}` restricts sampling to supplied
cups. Otherwise the catalog is shared with the browser: twelve generated cups plus
CLI-generated entries under `cups/generated/cups/`. These IDs are evaluator inputs,
not policy observations. `reset(options={"cup_id": ...})` is also supported.

## Public observation and info

Only `obs` and the filtered `info` are suitable for a future policy. They contain
no object identifier, true material, filenames, object pose, landed-bin metadata,
raw skill messages, or raw exception text. The browser's `/api/state` is a separate
debugging interface and is **not** a substitute for this filtered observation.

| Observation field | Meaning |
| --- | --- |
| `rgb` | Current upright H×W×3 uint8 RGB image |
| `initial_rgb` | Retained reset image, before any manipulation/probing |
| `pre_action_rgb` | Image immediately before the latest action; `None` at reset |
| `pre_knock_rgb` | Image before the latest attempted knock; `None` before probing |
| `last_action` | Known skill name, or `None` at reset / for an unknown action |
| `last_action_success` | Physical skill success; `None` at reset |
| `last_action_error` | Sanitized error code, or `None` |
| `audio_probabilities` | Ordered dictionary: ceramic, glass, metal, plastic; initially `None` |
| `audio_confidence`, `audio_entropy` | Maximum probability and natural-log entropy, or `None` |
| `knock_count` | Successfully completed physical knocks, even if audio was unavailable |
| `step_count` | Number of action requests, including invalid ones |
| `available_actions` | Allowed skill names; empty when the episode ends |

Returned arrays/dictionaries are copies. `info` contains only `error`, `audio_status`,
`termination_reason`, and `rgb_is_current`. Errors never disclose underlying paths
or privileged state. `rgb_is_current=False` indicates a rendering failure with the
previous image retained; the episode is truncated in that case.

Audio persists through non-knock actions. Each new knock clears previous audio;
only valid feedback from a successful knock replaces it. Initial RGB and the latest
pre-knock RGB remain separate from the audio prediction for later pseudo-label pairing.
`allow_knock=False` removes/rejects Knock for vision-only evaluation: no audio is sampled.

Within an episode, repeated waveform hashes (or clip identities when hashes are
absent) are suppressed: `audio_status="duplicate"` and public audio probabilities
are `None`. Missing recording identity yields `identity_unavailable`. Successful
physical knocks still count; raw audio remains in private action logs. Identity
tracking resets with each episode and never exposes recording identifiers publicly.

## Actions and episode endings

Actions: `pick`, `knock`, `sort_ceramic`, `sort_glass`, `sort_metal`, `sort_plastic`.
Knock and Sort already pick up automatically; an explicit Pick is optional. The
existing skills enforce grasp width, upright pose, impact detection, and stable placement.
The wrapper does not invent additional prerequisites or learned control.

- Any valid `sort_*` attempt terminates the episode, including physical failure.
- Other normal skill failures return `last_action_success=False` and permit retry
  while the action budget remains. Their detailed reasons are logged privately.
- Invalid/disabled actions do not execute physics, report `invalid_action`, and
  consume one action. Reaching `max_actions` without sorting truncates the episode.
- Sorting on the final allowed action terminates normally, without limit truncation.
- Unexpected execution errors truncate; if the action was Sort, both flags are true.
- A failed render truncates and marks the image stale; physical skill success remains
  separate from observation delivery success.
- Stepping before reset or after an ending raises `RuntimeError`. Reset failures raise
  explicitly and cannot return a previous episode's observation.
- `abort()`, resetting an unfinished episode, and closing an unfinished episode record
  truncation with `aborted`, `reset`, and `closed`, respectively. `close()` is idempotent.

Reward defaults to zero. Optional nonnegative `action_cost` and `knock_cost` subtract
fixed costs per action/valid knock attempt. Reward never encodes the hidden true label.

## Private results and logs

`get_episode_result()` returns an evaluator-only summary: episode ID, seed, private
cup ID, true/predicted material, classification correctness, physical success, knock
count, action count, ending flags, and reason. Classification correctness compares
the chosen bin label with ground truth. Physical success means the existing skill
confirmed placement in the requested bin. Either can succeed while the other fails.
Before a sorting decision, both classification correctness and placement success are `None`.

When `log_dir` is supplied:

- `episodes.jsonl` appends `reset`, `action`, and `end` records (or `reset_failed`).
- `<episode_id>/000_rgb.png` is the initial image; numbered PNGs are post-action images.
- Reset records include seed, private cup ID/XML path, cup metadata, and configuration.
- Action records include raw skill outcomes/errors, selected audio clip/provenance,
  probabilities, initial/pre-action/pre-knock/current image paths, and counts.
- End records contain the separate classification and physical evaluation outcomes.

The selected clip path and cup identifier are recorded in addition to seeds. Reusing
an explicit seed and the same catalog/assets replays selection; generated episode IDs
remain unique. `seed=None` creates and logs a fresh seed. No episode logs or images
are written when `log_dir=None`; the default catalog still generates ignored cup assets. Use distinct output directories for concurrent processes; a wrapper is
single-threaded, and its JSONL logger is not a multi-process logging service.

These logs contain ground truth and must **not** be fed wholesale to the VLM. A future
training exporter should explicitly select RGB and acceptable acoustic pseudo-labels.
No exporter, pseudo-label filtering, VLM training, or cross-episode learning is added here.

The [Stage 1 VLM demo](../vlm/README.md) uses `record_policy_event()` to append
`vlm_prediction`, `vlm_knock`, `vlm_summary`, and `vlm_error` diagnostics to this same
JSONL stream. These use a `policy_data` payload. Its summary follows the terminal
`end` record and includes private evaluation results; only RGB and validated audio
probabilities enter the VLM. The original scripted demo is unchanged.

## Checks and limitations

```bash
.venv/bin/python -m unittest discover -s tests -v
KNOCK2SEE_EPISODE_TEST=1 .venv/bin/python -m unittest discover -s tests -p test_episode_live.py -v
```

Unit tests cover policy-data filtering, image retention/copying, action limits, failed
skills, malformed/missing audio, exceptions, reset, abort, vision-only mode, rewards,
and log separation. Real rendering/physics tests are opt-in.

Audio still uses the existing same-material sampling and verified per-clip teacher
cache, including train/valid/test recordings. It does not model strike-dependent
acoustics, and these smoke tests do not establish held-out generalization. Successful
knock count is a skill-completion count: a failed skill may have touched the table
before losing its grasp, which the current skill API does not report as a completed knock.
The wrapper does not share its simulation instance with the browser server.

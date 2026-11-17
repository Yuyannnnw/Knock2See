# Stage 1: frozen iterative VLM inference

`knock2see_vlm` scores ceramic, glass, metal, and plastic with
`Qwen/Qwen3-VL-2B-Instruct`. The frozen model is loaded once per demo process and
reused across episodes. No training, LoRA, distillation, or cross-episode learning
is implemented. Acoustic feedback changes the prompt, not model weights.

## Setup and run

From the repository root, after setting up the simulator (see
[simulation/README.md](../simulation/README.md)):

```bash
# Mock mode needs no torch, Transformers, or model download.
simulation/.venv/bin/python -m pip install -e ./vlm
simulation/.venv/bin/python -m knock2see_vlm.demo --mock --cup-id browser:cup_0004

# Real inference: install a torch build appropriate for your hardware first.
simulation/.venv/bin/python -m pip install -e './vlm[qwen]'
simulation/.venv/bin/python -m knock2see_vlm.demo \
  --policy uncertainty --entropy-threshold 1.0 --max-knocks-per-object 3 \
  --all-materials

# Vision-only comparison, same checkpoint and inputs.
simulation/.venv/bin/python -m knock2see_vlm.demo --policy never_knock --all-materials
```

The simulator must be importable, normally through its editable installation.
The VLM demo defaults to `--camera robot0_eye_in_hand` (wrist camera), at
256 × 256 pixels. Its fixed simulated mount is offset clear of the palm and aimed
at the cup's spawn area at the robot's home pose. The initial wrist image is
captured before picking/knocking and reused for all predictions. The camera does
not track the cup or use its hidden pose/material. Use `--size 512` for a larger
render, or `--camera overview` to reproduce the earlier wide-view input.
For source-only runs use `PYTHONPATH=vlm:simulation` from the repository root.
`--device cpu` selects CPU, `--device cuda:0` a GPU, and `--device auto` uses
Transformers/Accelerate placement. `--model` accepts a local checkpoint directory.
`--local-files-only` prevents downloading missing model files. Model-loading errors
are explicit: there is no automatic mock fallback. The CLI's `--mock` output and
logged predictor metadata explicitly identify synthetic predictions.

Dependencies tested here: Python 3.9, torch 2.8.0+cpu, Transformers 4.57.6,
Accelerate 1.10.1. CPU dependencies were installed for scoring tests. No CUDA GPU
was available, and **pretrained Qwen inference remains unverified**. No model
weights were downloaded. The real simulator/skills/audio pipeline was exercised
with the explicitly synthetic predictor; this is not a recognition benchmark.

## Prediction contract and scoring

```python
from knock2see_vlm import QwenMaterialPredictor

vlm = QwenMaterialPredictor()  # Construct once, outside the episode loop.
vision = vlm.predict_proba(image)
conditioned = vlm.predict_proba(image, audio_history=[
    {"ceramic": .1, "glass": .2, "metal": .1, "plastic": .6},
])
```

Images are RGB PIL images or H×W×3 uint8 arrays. Outputs are dictionaries in the
fixed order ceramic, glass, metal, plastic. Audio entries must contain exactly
those four keys with finite, nonnegative probabilities summing to one.

The processor's chat template creates the common image/text prefix. Each candidate
is the literal material name followed by `<|im_end|>`. The scorer checks that full
candidate tokenization preserves the prefix, then sums the correctly shifted
next-token log probabilities over **all answer tokens including the end token**.
It excludes prompt/image tokens and performs no token-count averaging. Four
sequential forwards avoid holding four image/prompt batches in memory. Only logits
needed for answer scoring are requested; the model runs in eval/inference mode
with gradients and KV caching disabled.

The four sequence log likelihoods are normalized with a numerically stable
softmax, optionally divided by `--temperature` (default 1). These are relative
candidate scores, **not necessarily calibrated material probabilities**. No
calibration fitting is performed. Candidate wording, token length, prompt wording,
and temperature can affect results. The prompt presents the full chronological
history as uncertain acoustic evidence and explicitly allows correlated errors.
It does not multiply acoustic probabilities or replace the VLM decision with an
audio argmax.

Implementation follows the [Qwen model interface](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
and [Transformers Qwen3-VL API](https://huggingface.co/docs/transformers/model_doc/qwen3_vl).

## Episode policy

`run_episode(env, predictor, ...)` integrates with the existing
[Knock2SeeEnv](../simulation/EPISODES.md). `initial_rgb` is copied at reset and used
for every prediction; post-knock images never replace it. Only this image and
validated audio probability dictionaries are passed to the predictor. The caller
can select a private cup ID, but it is never included in a model prompt.

- `never_knock`: predict once and sort by the VLM argmax.
- `uncertainty`: knock while entropy is at or above the threshold, reconsider
  using the complete accepted history, and repeat up to the budget.
- Entropy uses natural logarithms (nats); its range is 0 to ln(4). The default
  threshold 1.0 is an unvalidated experimental setting.
- `max_knocks_per_object` defaults to 3 and caps **attempts**, including failures.
  Successful physical knocks and accepted audio observations are recorded separately.
- Knock and Sort already pick internally; the policy introduces no new robot skill.
  It reserves one environment action for Sort, so a smaller `max_actions` may stop
  probing earlier than the knock budget.
- Failed knocks or unavailable/malformed/unidentifiable audio stop probing and
  sort using the latest valid VLM prediction, if the episode is still active.
  Duplicate audio is skipped; another attempt is allowed within the budget.
- Termination/truncation stops all actions. Prediction errors log `vlm_error`, abort
  the episode, and propagate; they never become an invented material decision.
- Ties use the fixed class order. Classification mistakes are valid experiment
  outcomes; a physically failed/incomplete pipeline makes the demo exit nonzero.

The existing audio sampler draws with replacement from a material-matched pool.
The episode wrapper suppresses repeated waveform hashes (falling back to private
clip identity when hashes are absent). Only the status `duplicate`, not the
identity, is public. Distinct recordings can still share correlated teacher errors;
they are not guaranteed independent measurements. The sampled recordings are not
strike-dependent synthesized audio, and the existing pool spans train/valid/test.
This Stage 1 demonstration establishes no held-out learning claim.

## Logs and validation

By default the demo appends to `simulation/artifacts/vlm_episodes/episodes.jsonl`.
Existing reset/action/end records, RGB files, raw audio metadata, and evaluation
fields remain intact. Additional events use a `policy_data` payload:

- `vlm_prediction`: vision-only or audio-conditioned probabilities, entropy,
  history, and knock attempt index.
- `vlm_knock`: physical success, audio status/probabilities, whether evidence was
  accepted, latest VLM probabilities/entropy, and whether the prediction changed
  through a new inference call (`prediction_updated`).
- `vlm_summary`: full prediction/knock history, predictor configuration, final VLM
  decision, attempt/success counts, stop reason, and private evaluator result
  including classification correctness and physical sorting success.
- `vlm_error`: exception details on inference/policy failure; the environment also
  records its terminal abort event.

`knock_budget_exhausted` means all allowed attempts were used.
`forced_by_knock_budget` means the policy was still uncertain and stopped for that
reason; reaching low entropy on the last allowed knock does not set this flag.
A summary is appended **after** the normal terminal `end` event. Join by episode ID.
Private logs and `get_episode_result()` must never be fed wholesale to a predictor.
The existing scripted `knock2see_sim.demo_episode` is preserved.

```bash
PYTHONPATH=vlm:simulation simulation/.venv/bin/python -m unittest discover -s vlm/tests -v
PYTHONPATH=simulation simulation/.venv/bin/python -m unittest discover -s simulation/tests -v
```

The VLM tests use mock robot/VLM outputs and synthetic torch logits to verify
multi-token causal scoring, complete history, fixed images, VLM-owned decisions,
budgets, duplicates, failure handling, and logging. Torch scoring tests skip when
the optional dependency is absent. To exercise real physics with synthetic
predictions, run the `--mock` demo above; it intentionally predicts metal after
audio even when the teacher favors another material. Do not interpret its
accuracy or entropy as VLM performance.

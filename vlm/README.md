# Knock2See VLM

`knock2see_vlm` scores ceramic, glass, metal, and plastic with
`Qwen/Qwen3-VL-2B-Instruct`.

- **Stage 1** performs frozen, audio-conditioned VLM inference: acoustic feedback
  changes the prompt, not model weights (sections below).
- **Stage 2** learns vision from knocks across episodes, from held-out audio-teacher
  predictions ([Stage 2](#stage-2-learning-vision-from-knocks)): a softmax head on frozen
  Qwen features, or Qwen with LoRA adapters plus a head ([LoRA](#lora-student)).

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

The original Stage 1 validation used Python 3.9, torch 2.8.0+cpu, Transformers 4.57.6,
Accelerate 1.10.1 and synthetic predictions; no CUDA GPU or model weights were used then.
Validation of real Qwen inference and feature extraction is recorded separately. The real simulator/skills/audio pipeline was exercised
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

## Stage 1 evaluation on a dataset

`stage1_eval.py` measures Stage 1 on many cups: the frozen predictor scores each cup's
wrist image (`rgb.png` from `dataset.py`, identical to the episode's `initial_rgb`), then
re-scores the same image after 1..K knocks with the full audio history in the prompt, as
the episode policy does. Knocks draw distinct recordings of the cup's material from
`teacher.py` (held-out `valid`/`test` clips by default), so no physics runs, as in Stage 2's
fast loop. It reports classification, not physical sorting.

One trajectory p_0..p_K per cup and seed serves every stopping rule: `never` (zero-shot),
`always_k` (fixed k knocks) and `uncertainty_<tau>` (knock while entropy >= tau, at most K,
as in `policy.py`). Arms with identical evidence and knock decisions: `vlm` (Stage 1
re-scoring), `product` (normalized p_0 * mean audio, `learning.fuse`) and `audio` (mean audio
alone). Per arm and rule: accuracy, per-class accuracy, confident errors, knocks, and the
share of cups the audio fixed (wrong -> right) or broke (right -> wrong), with mean and
standard deviation over seeds. Seeds vary the audio draws only; p_0 is seed-independent.

```bash
python -m knock2see_vlm.stage1_eval --dataset $D --cue-strength 1.0 --split test \
  --max-knocks 3 --taus 0.3 0.5 0.8 1.0 --seeds 0 1 2 --local-files-only --out s1_cs1.00.json
```

The result JSON records the configuration, teacher accuracy on the chosen pool, prompts and
versions; `<out>.trajectories.jsonl` keeps every cup's scores, audio and clip ids. Cost is
4 forwards per prediction: (1 + K x seeds) predictions per cup. `--limit N` (a multiple of
4 keeps materials balanced) runs a smoke test. `--view crop` scores the fixed crop that
`features.py` and `lora.py` use instead of the full image (default `full`). `--allow-teacher-training-clips
--teacher-splits train valid test` is the training-inclusive ablation, as in Stage 2.
Knocks draw from the RealImpact test objects only by default (`--teacher-splits test`, one
object per material: `78_CeramicCup`, `93_GreenGoblet`, `90_MetalLadle`, `100_Frisbee`), so the
validation objects stay free for tuning; `--teacher-splits valid test` is the two-object pool used
by the results before 2026-12-03. The current teacher's seed search used test accuracy
(`../audio/README.md`), so its accuracy on these four objects is optimistic.

## Stage 2: learning vision from knocks

The visual student is a softmax-regression head on frozen Qwen features. Each episode
shows one new cup: the head predicts from the wrist image, the robot knocks if the
prediction's entropy is at least `tau` (nats), a confident audio prediction becomes a
training target, and the head is refit every few episodes. Held-out test cups are scored
vision-only. Modules: `dataset.py` (cups + wrist images), `features.py` (Qwen features),
`teacher.py` (held-out audio), `learning.py` (online loop, oracle, zero-shot baseline).

**Fast loop.** A cup's wrist image is pixel-identical across reset seeds, and the
simulator's knock audio depends only on the material, so episodes reuse one rendered
image per cup and draw audio from the teacher cache without running physics. Physics
spot-checks with the learned head and the same audio restriction are separate.

**Held-out audio only.** Knocks draw from the RealImpact `valid` and `test` clips (two
objects per material) that the teacher was not trained on; `train` is rejected. The
teacher is noisy there, and on ceramic it mostly predicts glass: at `accept_conf=0.5`
roughly 47 of 400 ceramic clips are accepted and about 6% of those are labelled ceramic.
Report per-class accuracy and confident errors: fewer knocks can also mean a confidently
wrong head. Valid/test recordings are excluded from teacher gradient training, but the
validation recordings selected its checkpoint and calibrated its temperature.
`--allow-teacher-training-clips --teacher-splits train valid test` enables the
training-inclusive ablation on all 8,000 clips. This pool is lower-noise (93.66% audited
accuracy), not noiseless or held-out; ground-truth targets provide the clean-label control.

```bash
# Keep generated data off the 50 GB home directory.
D=/path/on/lab/storage/cups_v1
python -m knock2see_vlm.dataset --out $D --shard 0 --num-shards 17   # one per Slurm task
python -m knock2see_vlm.dataset --out $D --merge                     # checks inventory
HF_HOME=/path/on/lab/storage/hf_cache python -m knock2see_vlm.features \
  --dataset $D --out $D/features.npz --device cuda:0
python -m knock2see_vlm.learning --features $D/features.npz --cue-strength 0.5 \
  --mode oracle --out oracle.json            # stream-CV accuracy: choose difficulty here
python -m knock2see_vlm.learning --features $D/features.npz --cue-strength 0.5 \
  --probe always --labels gt --out h1_gt.json           # H1: same schedule for all targets
python -m knock2see_vlm.learning --features $D/features.npz --cue-strength 0.5 \
  --out h2.json                                         # H2: audio_hard, tau 0.8, 10 seeds
python -m knock2see_vlm.learning --features $D/features.npz --cue-strength 0.5 \
  --probe matched_random --out h2_random.json           # same probe count per block
python -m knock2see_vlm.learning --features $D/features.npz --cue-strength 0.5 \
  --probe matched_errors --out h2_errors.json           # same counts on wrong cups (oracle bound)
```

- Defaults: `audio_hard` targets, `tau=0.8`, one knock per probe, `accept_conf=0.5`,
  `l2=0.1`, refit every 10 episodes, evaluate every 20, seeds 0–9. Soft targets drive the
  head toward the teacher's own confidence, so at low `tau` probing need not stop
  (LoRA student, `tau` 0.5: soft targets knocked 100% of the cups at temperature 1.0 and 85%
  at 0.5, against 9% with hard targets; `results/lora_20261204/summary.md`);
  `--target-temperature` < 1 sharpens them as a separate ablation.
- H1 matrix: `--probe always` with `--labels gt`, `audio_hard`, `audio_soft` and
  `random`. Only a shared schedule gives every condition the same audio draws and accepted
  examples; under adaptive probing the target choice changes later probes.
- H2: `uncertainty` versus `matched_random` for the same target mode. Predeclared
  sensitivity settings: `tau` in {0.5, 0.8, 1.0} and soft-target temperature in {1.0, 0.5},
  each with its own matched random control. Matched random matches probe and knock
  expenditure per block, not the number of accepted labels; it is a retrospective control,
  not a deployable policy. The knock rule is inclusive (`entropy >= tau`), as in `policy.py`.
- Choose cue strengths (about 80/60/40% oracle accuracy) and the feature view from the
  oracle's stream cross-validation (`best_cv_accuracy`), never from test accuracy.
- Features: `<view>_last` is the normalized final state of the last prompt token,
  `<view>_image` its mean over image tokens; views `full` and `crop` (fixed box around the
  spawn point). `features.npz` records model, versions, prompt and manifest hash.
- Seeds vary stream order and audio draws, not the generated cups; cue strengths of the
  same cup are paired. Classification correctness is not physical sorting success.
- H3 (decomposition), simplified without multi-object scenes in the simulator: a scene is
  `--scene-size` (default 4) consecutive stream cups. `--scene grouped` regroups the stream so
  each scene holds cups of one material, with every material's scenes spread evenly over the
  stream (so early updates still see every material), and tells the robot so: after an accepted
  knock, the scene's later uncertain cups reuse that label instead of knocking (`reused`,
  `trained` and `label_correct` in the episode log; the reused labels also train the student
  unless `--no-train-on-reused`). `--no-scene-reuse` keeps the grouped order without reuse, to
  measure the effect of the order alone. `--freeze` never fits the student, so vision stays
  uniform. The 2x2 is `--freeze` or not, times `--scene none` or `grouped`; knocks saved by
  grouping with frozen vision are reasoning alone, those saved by learning with `--scene none`
  are learning alone. Report accuracy next to knocks. Grouped scenes do not combine with
  `matched_random`, `matched_errors` or `matched_material`.
- Uncertainty rule (`--uncertainty`, used with `--probe uncertainty` and the matched probes):
  `entropy` (default) knocks when the entropy of the student's probabilities is at least `tau`;
  for a LoRA ensemble (`--heads` > 1, below) that is the entropy of the heads' mean.
  `disagreement` knocks when the heads' top materials differ (untrained, uniform heads count as
  disagreeing; `tau` is not used to decide) and needs `--heads` >= 2; the episode log then adds
  `heads_disagree`.
- Material-matched control (`--probe matched_material`): runs the uncertainty reference, then
  `matched_random` (kept in the result as `block_random`), then a third fresh student whose random
  knocks match the reference's count per material in every eval block, drawn at random from that
  block's cups of that material (`learning.matched_material_mask`). It separates "which materials
  get knocked" from "which cup of a material gets knocked". It reads the true labels, so it is an
  analysis control, not a deployable policy. Every matched result keeps the reference's per-cup
  `episodes` under `matched_to`, so its knocks per material can be counted afterwards.

### LoRA student

`lora.py` is the proposal's optional LoRA variant. It plugs into the same loop
(`learning.run_student`), so the probe, target, teacher and matched-random options are the
same. The student is Qwen3-VL-2B with LoRA adapters (rank 8 by default) on the language
model's attention projections plus a linear head on the normalized last-prompt-token state
(after a parameter-free LayerNorm). Qwen's weights, including the vision encoder, stay
frozen. The head starts at zero, so predictions are uniform until the first update. Each
update warm-starts and takes `--steps-per-update` AdamW steps on mini-batches from the
whole accepted buffer (the frozen-feature head instead refits from scratch).

```bash
# Run in a GPU allocation; smoke-test peak memory and runtime on the actual MIG profile
# (--limit-stream/--limit-test, one seed) before launching all seeds.
HF_HOME=/path/on/lab/storage/hf_cache python -m knock2see_vlm.lora --dataset $D \
  --cue-strength 0.5 --view crop --local-files-only --save-dir runs/lora --out lora.json
```

Defaults: attempt an update every 20 episodes and at stream end, only when the accepted
buffer has grown; each update warm-starts AdamW for 30 mini-batches of up to 8 examples
(LoRA lr 1e-4, head lr 1e-3, weight decay 0.01 on adapters and head). Each student reloads
the base model. `--save-dir` writes `seed<N>/adapter/` and `seed<N>/head.pt` (the student after
the last stream cup; for matched random, only the random-schedule student) and, when a val split
exists, `seed<N>/best_val_<phase>/` (`adapter/`, `head.pt`, `best_val.json`): the student at the
first best val accuracy of each phase (`always`, `uncertainty`, `matched_random`, ...), so the
uncertainty student of a matched run is kept too. The folder is written whole and then swapped in,
and a run clears its own `best_val_<phase>` folders when it starts. The summary reports the same
point as `best_val_episode`, `best_val_knocks` and `best_val_test_accuracy`. Use a separate
directory per condition. These
are inference artifacts, not resumable checkpoints, and no physics adapter loads them yet.
The installed `qwen` extra includes `peft`. `tests/test_lora.py` exercises the wiring on a tiny random Qwen3-VL on
CPU (it needs the cached processor files); it says nothing about model quality.

Other LoRA options:

- `--stream-mix glass=1400,ceramic=200,metal=200,plastic=200` builds an imbalanced stream: it
  keeps the first N stream cups (by index) of each listed material and drops unlisted ones.
  Test and val stay as rendered (balanced). `--limit-stream/--limit-test/--limit-val` take the
  first cups for smoke tests.
- `--heads N` (default 1) turns the head into an ensemble of N linear heads on the shared
  adapters. Each head starts from its own random weights and each accepted cup trains a fixed
  random half of the heads (bootstrap, at least one); the adapters learn from all of them.
  Predictions are the heads' mean probability; `--uncertainty disagreement` reads the heads
  one by one. `--heads 1` is the single zero-initialized head, unchanged. Saved heads record
  `heads` in `head.pt`'s settings.
- With `--probe matched_material` the best-val folders are `best_val_uncertainty`,
  `best_val_matched_random` and `best_val_matched_material`.

Trained adapters of the 2026-11-21 runs (results in `results/lora_20261121/summary.md`) are on
[Google Drive](https://drive.google.com/drive/folders/1Kl8dWJpJg0sFLS5QOHI_je2O-3eyVMMP?usp=drive_link), one folder per condition with a `README.txt` listing what each one is.
Trained adapters of the 2026-12-04 runs (results in `results/lora_20261204/summary.md`) are on
[Google Drive](https://drive.google.com/drive/folders/1NiuhWPYFUAVVpBXU_MozQlG1z2cLG03_?usp=drive_link), laid out the same way
(cue-0.5 folders start with `cue0.5_`; soft-label folders contain `audio-soft-T<temperature>`).


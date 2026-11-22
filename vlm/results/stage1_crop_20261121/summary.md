# Stage 1 evaluation, crop view, 2026-11-21

Frozen Qwen3-VL-2B (`stage1_eval.py`) on the `dataset.py` test cups: 200 cups per cue strength (50 per material), at most 3 knocks, seeds [0, 1, 2], audio from the teacher's valid/test recordings. Wrist camera, 256 px. Same cups, rules and seeds as `../stage1_20261117` (full image), but every image is the fixed crop [48, 32, 208, 192] resized to 256 px (`--view crop`, the view `lora.py` trains on). Repo commit 52c9e15 plus the `--view` option added in the commit that adds these results; torch 2.8.0+cu128, transformers 4.57.6, RTX 5070 Ti.

Accuracy, mean ± standard deviation over seeds. Cue strength 1.0 = materials look far apart, 0.0 = identical on average. `x`: no knock, so no audio. Rows with some knocks use the vision-only prediction for unknocked cups in every arm.

Teacher accuracy on this audio pool: ceramic 0.365, glass 0.540, metal 1.000, plastic 1.000.

## VLM re-scoring (Stage 1)

| rule | knocks (cue 1.0) | cue 1.00 | cue 0.75 | cue 0.50 | cue 0.25 | cue 0.00 |
|---|---|---|---|---|---|---|
| `never` | 0.00 | 0.240 ± 0.000 | 0.225 ± 0.000 | 0.225 ± 0.000 | 0.215 ± 0.000 | 0.245 ± 0.000 |
| `always_1` | 1.00 | 0.693 ± 0.010 | 0.692 ± 0.012 | 0.685 ± 0.005 | 0.682 ± 0.012 | 0.695 ± 0.013 |
| `always_2` | 2.00 | 0.725 ± 0.009 | 0.720 ± 0.013 | 0.718 ± 0.010 | 0.710 ± 0.013 | 0.712 ± 0.008 |
| `always_3` | 3.00 | 0.730 ± 0.005 | 0.722 ± 0.006 | 0.717 ± 0.003 | 0.720 ± 0.009 | 0.727 ± 0.010 |
| `uncertainty_0.3` | 1.32 | 0.697 ± 0.008 | 0.697 ± 0.003 | 0.692 ± 0.008 | 0.692 ± 0.013 | 0.703 ± 0.008 |
| `uncertainty_0.5` | 0.94 | 0.608 ± 0.008 | 0.573 ± 0.003 | 0.582 ± 0.006 | 0.560 ± 0.005 | 0.590 ± 0.005 |
| `uncertainty_0.8` | 0.28 | 0.352 ± 0.010 | 0.340 ± 0.005 | 0.338 ± 0.003 | 0.340 ± 0.005 | 0.337 ± 0.006 |
| `uncertainty_1.0` | 0.04 | 0.252 ± 0.003 | 0.240 ± 0.000 | 0.237 ± 0.003 | 0.222 ± 0.003 | 0.247 ± 0.003 |

## product: p_0 x mean audio

| rule | knocks (cue 1.0) | cue 1.00 | cue 0.75 | cue 0.50 | cue 0.25 | cue 0.00 |
|---|---|---|---|---|---|---|
| `never` | 0.00 | x | x | x | x | x |
| `always_1` | 1.00 | 0.478 ± 0.012 | 0.463 ± 0.003 | 0.453 ± 0.006 | 0.450 ± 0.000 | 0.475 ± 0.010 |
| `always_2` | 2.00 | 0.487 ± 0.006 | 0.472 ± 0.008 | 0.468 ± 0.003 | 0.463 ± 0.008 | 0.493 ± 0.010 |
| `always_3` | 3.00 | 0.492 ± 0.003 | 0.477 ± 0.008 | 0.475 ± 0.005 | 0.468 ± 0.010 | 0.497 ± 0.003 |
| `uncertainty_0.3` | 1.32 | 0.483 ± 0.008 | 0.478 ± 0.003 | 0.477 ± 0.008 | 0.472 ± 0.006 | 0.493 ± 0.006 |
| `uncertainty_0.5` | 0.94 | 0.415 ± 0.009 | 0.400 ± 0.000 | 0.405 ± 0.009 | 0.392 ± 0.006 | 0.418 ± 0.006 |
| `uncertainty_0.8` | 0.28 | 0.287 ± 0.010 | 0.278 ± 0.003 | 0.273 ± 0.003 | 0.273 ± 0.003 | 0.282 ± 0.003 |
| `uncertainty_1.0` | 0.04 | 0.245 ± 0.000 | 0.230 ± 0.000 | 0.230 ± 0.000 | 0.220 ± 0.000 | 0.245 ± 0.000 |

## audio alone

| rule | knocks (cue 1.0) | cue 1.00 | cue 0.75 | cue 0.50 | cue 0.25 | cue 0.00 |
|---|---|---|---|---|---|---|
| `never` | 0.00 | x | x | x | x | x |
| `always_1` | 1.00 | 0.723 ± 0.019 | 0.723 ± 0.019 | 0.723 ± 0.019 | 0.723 ± 0.019 | 0.723 ± 0.019 |
| `always_2` | 2.00 | 0.735 ± 0.013 | 0.735 ± 0.013 | 0.735 ± 0.013 | 0.735 ± 0.013 | 0.735 ± 0.013 |
| `always_3` | 3.00 | 0.733 ± 0.023 | 0.733 ± 0.023 | 0.733 ± 0.023 | 0.733 ± 0.023 | 0.733 ± 0.023 |
| `uncertainty_0.3` | 1.32 | 0.740 ± 0.005 | 0.740 ± 0.010 | 0.737 ± 0.006 | 0.730 ± 0.010 | 0.733 ± 0.016 |
| `uncertainty_0.5` | 0.94 | 0.660 ± 0.005 | 0.622 ± 0.003 | 0.623 ± 0.010 | 0.598 ± 0.008 | 0.612 ± 0.003 |
| `uncertainty_0.8` | 0.28 | 0.372 ± 0.008 | 0.363 ± 0.008 | 0.350 ± 0.000 | 0.347 ± 0.006 | 0.338 ± 0.003 |
| `uncertainty_1.0` | 0.04 | 0.255 ± 0.000 | 0.242 ± 0.003 | 0.237 ± 0.003 | 0.222 ± 0.003 | 0.247 ± 0.003 |

## Per-material accuracy, VLM arm, seed 0

| cue | rule | ceramic | glass | metal | plastic | fixed | broken |
|---|---|---|---|---|---|---|---|
| 1.00 | `never` | 0.00 | 0.96 | 0.00 | 0.00 | 0.000 | 0.000 |
| 1.00 | `always_1` | 0.00 | 0.74 | 1.00 | 1.00 | 0.510 | 0.065 |
| 1.00 | `always_3` | 0.02 | 0.88 | 1.00 | 1.00 | 0.515 | 0.030 |
| 0.75 | `never` | 0.00 | 0.90 | 0.00 | 0.00 | 0.000 | 0.000 |
| 0.75 | `always_1` | 0.00 | 0.74 | 1.00 | 1.00 | 0.520 | 0.060 |
| 0.75 | `always_3` | 0.02 | 0.84 | 1.00 | 1.00 | 0.530 | 0.040 |
| 0.50 | `never` | 0.00 | 0.90 | 0.00 | 0.00 | 0.000 | 0.000 |
| 0.50 | `always_1` | 0.02 | 0.72 | 1.00 | 1.00 | 0.525 | 0.065 |
| 0.50 | `always_3` | 0.02 | 0.84 | 1.00 | 1.00 | 0.530 | 0.040 |
| 0.25 | `never` | 0.00 | 0.86 | 0.00 | 0.00 | 0.000 | 0.000 |
| 0.25 | `always_1` | 0.02 | 0.68 | 1.00 | 1.00 | 0.525 | 0.065 |
| 0.25 | `always_3` | 0.02 | 0.82 | 1.00 | 1.00 | 0.540 | 0.045 |
| 0.00 | `never` | 0.00 | 0.98 | 0.00 | 0.00 | 0.000 | 0.000 |
| 0.00 | `always_1` | 0.02 | 0.74 | 1.00 | 1.00 | 0.505 | 0.060 |
| 0.00 | `always_3` | 0.02 | 0.84 | 1.00 | 1.00 | 0.510 | 0.040 |

## Crop vs full image, VLM arm (mean over seeds)

| cue | view | `never` | `always_1` | `always_3` | `uncertainty_0.5` (knocks) | confident error, `never` |
|---|---|---|---|---|---|---|
| 1.00 | full | 0.220 | 0.685 | 0.732 | 0.683 (1.01) | 0.230 |
| 1.00 | crop | 0.240 | 0.693 | 0.730 | 0.608 (0.94) | 0.315 |
| 0.75 | full | 0.225 | 0.682 | 0.730 | 0.675 (1.08) | 0.225 |
| 0.75 | crop | 0.225 | 0.692 | 0.722 | 0.573 (0.98) | 0.340 |
| 0.50 | full | 0.230 | 0.680 | 0.728 | 0.688 (1.09) | 0.195 |
| 0.50 | crop | 0.225 | 0.685 | 0.717 | 0.582 (1.01) | 0.360 |
| 0.25 | full | 0.230 | 0.677 | 0.728 | 0.673 (1.14) | 0.205 |
| 0.25 | crop | 0.215 | 0.682 | 0.720 | 0.560 (1.03) | 0.400 |
| 0.00 | full | 0.255 | 0.695 | 0.730 | 0.690 (1.20) | 0.185 |
| 0.00 | crop | 0.245 | 0.695 | 0.727 | 0.590 (1.02) | 0.360 |

Looking only, the crop is no better than the full image (about 0.22-0.25). With a fixed number of knocks both views match audio alone. With `uncertainty_0.5` the crop is about 0.10 lower: unknocked crop predictions are more often confidently wrong, so fewer cups get knocked.

`full_vs_crop_cs1.00.png`: one test cup per material, full image with the crop box, and the crop. Files: `s1_crop_cs<cue>.json` (all metrics, per seed and summarized, configuration, provenance), `s1_crop_cs<cue>.trajectories.jsonl` (per cup and seed: VLM scores after 0..K knocks, audio, clip ids), `run.log`.

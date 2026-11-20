# Stage 1 evaluation, 2026-11-17

Frozen Qwen3-VL-2B (`stage1_eval.py`) on the `dataset.py` test cups: 200 cups per cue strength (50 per material), at most 3 knocks, seeds [0, 1, 2], audio from the teacher's valid/test recordings. Wrist camera, 256 px. Repo commit 2ac7693 with `stage1_eval.py` as added in the commit that adds these results (it differed only in the console table layout); torch 2.8.0+cu128, transformers 4.57.6, RTX 5070 Ti.

Accuracy, mean ± standard deviation over seeds. Cue strength 1.0 = materials look far apart, 0.0 = identical on average. `x`: no knock, so no audio. Rows with some knocks use the vision-only prediction for unknocked cups in every arm.

Teacher accuracy on this audio pool: ceramic 0.365, glass 0.540, metal 1.000, plastic 1.000.

## VLM re-scoring (Stage 1)

| rule | knocks (cue 1.0) | cue 1.00 | cue 0.75 | cue 0.50 | cue 0.25 | cue 0.00 |
|---|---|---|---|---|---|---|
| `never` | 0.00 | 0.220 ± 0.000 | 0.225 ± 0.000 | 0.230 ± 0.000 | 0.230 ± 0.000 | 0.255 ± 0.000 |
| `always_1` | 1.00 | 0.685 ± 0.009 | 0.682 ± 0.010 | 0.680 ± 0.009 | 0.677 ± 0.012 | 0.695 ± 0.010 |
| `always_2` | 2.00 | 0.720 ± 0.009 | 0.720 ± 0.010 | 0.713 ± 0.012 | 0.712 ± 0.013 | 0.715 ± 0.009 |
| `always_3` | 3.00 | 0.732 ± 0.008 | 0.730 ± 0.017 | 0.728 ± 0.015 | 0.728 ± 0.016 | 0.730 ± 0.013 |
| `uncertainty_0.3` | 1.37 | 0.702 ± 0.013 | 0.703 ± 0.018 | 0.703 ± 0.019 | 0.702 ± 0.020 | 0.708 ± 0.010 |
| `uncertainty_0.5` | 1.01 | 0.683 ± 0.003 | 0.675 ± 0.013 | 0.688 ± 0.013 | 0.673 ± 0.018 | 0.690 ± 0.005 |
| `uncertainty_0.8` | 0.32 | 0.385 ± 0.009 | 0.355 ± 0.005 | 0.388 ± 0.003 | 0.343 ± 0.003 | 0.362 ± 0.010 |
| `uncertainty_1.0` | 0.01 | 0.215 ± 0.000 | 0.230 ± 0.000 | 0.230 ± 0.000 | 0.235 ± 0.000 | 0.255 ± 0.000 |

## product: p_0 x mean audio

| rule | knocks (cue 1.0) | cue 1.00 | cue 0.75 | cue 0.50 | cue 0.25 | cue 0.00 |
|---|---|---|---|---|---|---|
| `never` | 0.00 | x | x | x | x | x |
| `always_1` | 1.00 | 0.440 ± 0.009 | 0.447 ± 0.010 | 0.462 ± 0.012 | 0.450 ± 0.005 | 0.468 ± 0.006 |
| `always_2` | 2.00 | 0.455 ± 0.005 | 0.458 ± 0.016 | 0.468 ± 0.008 | 0.458 ± 0.012 | 0.482 ± 0.012 |
| `always_3` | 3.00 | 0.458 ± 0.012 | 0.462 ± 0.016 | 0.468 ± 0.015 | 0.463 ± 0.013 | 0.500 ± 0.009 |
| `uncertainty_0.3` | 1.37 | 0.465 ± 0.005 | 0.462 ± 0.006 | 0.477 ± 0.003 | 0.467 ± 0.010 | 0.497 ± 0.010 |
| `uncertainty_0.5` | 1.01 | 0.443 ± 0.006 | 0.433 ± 0.003 | 0.458 ± 0.003 | 0.447 ± 0.006 | 0.470 ± 0.010 |
| `uncertainty_0.8` | 0.32 | 0.280 ± 0.005 | 0.275 ± 0.005 | 0.320 ± 0.009 | 0.280 ± 0.009 | 0.325 ± 0.005 |
| `uncertainty_1.0` | 0.01 | 0.215 ± 0.000 | 0.230 ± 0.000 | 0.232 ± 0.003 | 0.235 ± 0.000 | x |

## audio alone

| rule | knocks (cue 1.0) | cue 1.00 | cue 0.75 | cue 0.50 | cue 0.25 | cue 0.00 |
|---|---|---|---|---|---|---|
| `never` | 0.00 | x | x | x | x | x |
| `always_1` | 1.00 | 0.723 ± 0.019 | 0.723 ± 0.019 | 0.723 ± 0.019 | 0.723 ± 0.019 | 0.723 ± 0.019 |
| `always_2` | 2.00 | 0.735 ± 0.013 | 0.735 ± 0.013 | 0.735 ± 0.013 | 0.735 ± 0.013 | 0.735 ± 0.013 |
| `always_3` | 3.00 | 0.733 ± 0.023 | 0.733 ± 0.023 | 0.733 ± 0.023 | 0.733 ± 0.023 | 0.733 ± 0.023 |
| `uncertainty_0.3` | 1.37 | 0.738 ± 0.012 | 0.737 ± 0.014 | 0.737 ± 0.010 | 0.730 ± 0.022 | 0.735 ± 0.015 |
| `uncertainty_0.5` | 1.01 | 0.698 ± 0.013 | 0.693 ± 0.019 | 0.713 ± 0.019 | 0.698 ± 0.015 | 0.707 ± 0.013 |
| `uncertainty_0.8` | 0.32 | 0.390 ± 0.010 | 0.360 ± 0.005 | 0.393 ± 0.003 | 0.347 ± 0.006 | 0.362 ± 0.006 |
| `uncertainty_1.0` | 0.01 | 0.215 ± 0.000 | 0.230 ± 0.000 | 0.230 ± 0.000 | 0.235 ± 0.000 | x |

## Per-material accuracy, VLM arm, seed 0

| cue | rule | ceramic | glass | metal | plastic | fixed | broken |
|---|---|---|---|---|---|---|---|
| 1.00 | `never` | 0.04 | 0.84 | 0.00 | 0.00 | 0.000 | 0.000 |
| 1.00 | `always_1` | 0.10 | 0.60 | 1.00 | 1.00 | 0.540 | 0.085 |
| 1.00 | `always_3` | 0.04 | 0.86 | 1.00 | 1.00 | 0.540 | 0.035 |
| 0.75 | `never` | 0.06 | 0.84 | 0.00 | 0.00 | 0.000 | 0.000 |
| 0.75 | `always_1` | 0.08 | 0.60 | 1.00 | 1.00 | 0.535 | 0.090 |
| 0.75 | `always_3` | 0.04 | 0.80 | 1.00 | 1.00 | 0.540 | 0.055 |
| 0.50 | `never` | 0.04 | 0.88 | 0.00 | 0.00 | 0.000 | 0.000 |
| 0.50 | `always_1` | 0.10 | 0.60 | 1.00 | 1.00 | 0.540 | 0.095 |
| 0.50 | `always_3` | 0.04 | 0.82 | 1.00 | 1.00 | 0.535 | 0.050 |
| 0.25 | `never` | 0.08 | 0.84 | 0.00 | 0.00 | 0.000 | 0.000 |
| 0.25 | `always_1` | 0.08 | 0.60 | 1.00 | 1.00 | 0.525 | 0.085 |
| 0.25 | `always_3` | 0.04 | 0.80 | 1.00 | 1.00 | 0.540 | 0.060 |
| 0.00 | `never` | 0.10 | 0.92 | 0.00 | 0.00 | 0.000 | 0.000 |
| 0.00 | `always_1` | 0.16 | 0.62 | 1.00 | 1.00 | 0.535 | 0.095 |
| 0.00 | `always_3` | 0.08 | 0.78 | 1.00 | 1.00 | 0.530 | 0.070 |

Files: `s1_cs<cue>.json` (all metrics, per seed and summarized, configuration, provenance), `s1_cs<cue>.trajectories.jsonl` (per cup and seed: VLM scores after 0..K knocks, audio, clip ids), `run.log`.

# Vision-only test of the frozen VLM, 2026-12-03/04

`vision_eval.py`: Qwen3-VL-2B-Instruct and Qwen3-VL-4B-Instruct score the four labels from the wrist image alone (no audio), as the `never` rule of Stage 1. Cups: `dataset.py` test split, 200 per cue strength (50 per material), rendered with the new wrist camera of commit 40308c3, full view; cue strength 1.0 (strongest material cues) and 0.0 (control: materials look the same on average). Chance is 0.25.

Prompt: "You are seeing a bird's-eye view of the cup from the camera mounted on the robot arm's wrist. Identify the material of the cup in the RGB image. Answer with exactly one label: ceramic, glass, metal, or plastic. Do not include an explanation."

Scoring: summed log-likelihood of each answer, softmax over the four (temperature 1). With the answer prefix the assistant turn starts with `Material:` and the labels are scored as ` ceramic`, ` glass`, ` metal`, ` plastic` (one token each); without it, `ceramic` and `plastic` are two tokens.

Corrections (both divide the scores by a prior and renormalize): `content_free` uses the mean score of gray, black and white images (contextual calibration); `batch` uses the mean score over the 200 cups. If either lifted accuracy well above chance, the image would carry material information hidden by a label preference.

## Accuracy

| model | scoring | cue | raw | content_free | batch | raw predictions (c/g/m/p) |
|---|---|---|---|---|---|---|
| 2B | "Material:" + one token per label (current default) | 1.00 | 0.200 | 0.240 | 0.195 | 10/171/0/19 |
| 2B | "Material:" + one token per label (current default) | 0.00 | 0.260 | 0.245 | 0.270 | 6/174/0/20 |
| 4B | "Material:" + one token per label (current default) | 1.00 | 0.270 | 0.310 | 0.300 | 3/4/8/185 |
| 4B | "Material:" + one token per label (current default) | 0.00 | 0.245 | 0.280 | 0.270 | 0/3/11/186 |
| 2B | bare labels (ceramic/plastic are two tokens) | 1.00 | 0.220 | 0.225 | 0.185 | 8/192/0/0 |
| 2B | bare labels (ceramic/plastic are two tokens) | 0.00 | 0.235 | 0.240 | 0.275 | 5/195/0/0 |
| 4B | bare labels (ceramic/plastic are two tokens) | 1.00 | 0.275 | 0.290 | 0.305 | 1/14/18/167 |
| 4B | bare labels (ceramic/plastic are two tokens) | 0.00 | 0.245 | 0.275 | 0.250 | 0/9/21/170 |

## Label preference on content-free images (mean score of gray/black/white)

| model | scoring | ceramic | glass | metal | plastic |
|---|---|---|---|---|---|
| 2B | "Material:" + one token per label (current default) | 0.436 | 0.204 | 0.003 | 0.357 |
| 4B | "Material:" + one token per label (current default) | 0.062 | 0.001 | 0.000 | 0.937 |
| 2B | bare labels (ceramic/plastic are two tokens) | 0.378 | 0.327 | 0.005 | 0.290 |
| 4B | bare labels (ceramic/plastic are two tokens) | 0.001 | 0.000 | 0.000 | 0.999 |

## Reading

- Neither model recognizes the material from the image: every variant stays at 0.20-0.31, and cue 1.0 is not clearly above the 0.0 control (200 cups: about +-6 points).
- 2B answers glass for almost every cup, 4B plastic; the corrections do not recover accuracy, so the problem is not only a label-word preference.
- Scoring every label as one token changes accuracy by at most 2.5 points; two-token labels are not the cause.
- A LoRA student trained with true labels reached 0.86 at cue 1.0 (`../lora_20261121`, old camera), so the images do carry material information; the frozen models do not use it.

Files: `<model>_prefix.json` (current scoring) and `<model>.json` (bare labels): per-cup scores, labels, keys, content-free scores, metrics; `run.log`, `run_prefix.log`. Code: commit 40308c3 plus `vision_eval.py` and the answer-prefix option, added in commit 8d49392.

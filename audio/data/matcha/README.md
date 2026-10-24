# Matcha Sound dataset

Source: [`xf-zhao/Matcha-agent`, `Sound/resources`](https://github.com/xf-zhao/Matcha-agent/tree/4b198ba531136ef0adeaca3c3ac94b2a732dafd1/Sound/resources),
commit `4b198ba531136ef0adeaca3c3ac94b2a732dafd1`.

This local copy contains only Matcha's four material categories: ceramic, glass,
metal, and plastic. Its original `<material>/<train|test>/*.wav` layout is
preserved. Matcha defines a fifth `fibre` category in code but does not include a
corresponding resource directory and excludes it from its default training run.

Counts:

| Material | Train | Test |
|---|---:|---:|
| ceramic | 25 | 5 |
| glass | 19 | 5 |
| metal | 7 | 2 |
| plastic | 13 | 3 |

All files are stereo. Seventy use a 48,000 Hz sample rate and nine use 44,100 Hz.
The audio teacher selects channel 0 and resamples to 22,050 Hz before producing
one-second inputs. See the root README for training and evaluation instructions.

This dataset is very small and imbalanced. Use it to establish the pipeline, not
as evidence that the teacher will generalize to new objects or simulated audio.


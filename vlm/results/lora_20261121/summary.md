# LoRA student, 2026-11-21

Online learning with `lora.py` (Qwen3-VL-2B, LoRA rank 8 on q/k/v/o plus a linear head; Qwen's own weights frozen) on `cups_s2_cs1.00`: cue strength 1.0, a stream of 480 cups (120 per material) seen once each in a seeded order, then 200 test cups (50 per material). On a knock, one audio clip from the teacher's valid/test recordings; its prediction becomes a hard pseudo-label if max p >= 0.5. Test accuracy is vision only (no knocks at test), after the whole stream. Repo commit 52c9e15; RTX 5070 Ti. Adapters are not in the repo (about 12 MB per seed) but on [Google Drive](https://drive.google.com/drive/folders/1Kl8dWJpJg0sFLS5QOHI_je2O-3eyVMMP?usp=drive_link); for the matched runs the saved adapter is the matched-random student, the uncertainty student was not saved.

Teacher accuracy on this audio pool: ceramic 0.365, glass 0.540, metal 1.000, plastic 1.000. The frozen VLM looking only scores about 0.22 on the same kind of cups (`../stage1_20261117`).

## Round 1: what the labels are worth (3 seeds)

| run | view | seeds | knocks | pseudo-labels | label accuracy | test accuracy | ceramic | glass | metal | plastic |
|---|---|---|---|---|---|---|---|---|---|---|
| A: uncertainty, tau 0.8, audio labels | crop | 3 | 41.3 | 30.3 | 0.889 | 0.435 ± 0.061 | 0.00 | 0.56 | 0.57 | 0.61 |
| B: always knock, audio labels | crop | 3 | 480.0 | 344.0 | 0.877 | 0.613 ± 0.064 | 0.00 | 0.77 | 0.84 | 0.84 |
| C: always knock, true labels | crop | 3 | 480.0 | 344.0 | 1.000 | 0.863 ± 0.006 | 0.83 | 0.97 | 0.76 | 0.89 |

## Round 2: uncertainty vs a matched random schedule, and full image (10 seeds)

`matched_random`: for each seed, an uncertainty run, then a fresh student that knocks at random with the same number of knocks in every block of 20 cups.

| run | view | seeds | knocks | pseudo-labels | label accuracy | test accuracy | ceramic | glass | metal | plastic |
|---|---|---|---|---|---|---|---|---|---|---|
| uncertainty, tau 0.5 | crop | 10 | 110.8 | 75.8 | 0.853 | 0.555 ± 0.057 | 0.02 | 0.67 | 0.82 | 0.72 |
| matched random, tau 0.5 | crop | 10 | 110.8 | 79.7 | 0.890 | 0.556 ± 0.048 | 0.02 | 0.70 | 0.80 | 0.70 |
| uncertainty, tau 0.8 | crop | 10 | 39.4 | 28.8 | 0.909 | 0.426 ± 0.066 | 0.02 | 0.40 | 0.63 | 0.65 |
| matched random, tau 0.8 | crop | 10 | 39.4 | 28.3 | 0.897 | 0.463 ± 0.074 | 0.09 | 0.51 | 0.74 | 0.51 |
| uncertainty, tau 1.0 | crop | 10 | 27.5 | 20.5 | 0.914 | 0.406 ± 0.081 | 0.06 | 0.37 | 0.65 | 0.55 |
| matched random, tau 1.0 | crop | 10 | 27.5 | 20.4 | 0.908 | 0.406 ± 0.074 | 0.05 | 0.38 | 0.71 | 0.49 |
| Bfull: always knock, audio labels | full | 10 | 480.0 | 341.9 | 0.876 | 0.581 ± 0.049 | 0.03 | 0.67 | 0.82 | 0.80 |

Paired difference in test accuracy, uncertainty minus matched random:

- tau 0.5: -0.001 (paired t-test p = 0.95; uncertainty higher in 5/10 seeds, lower in 5/10)
- tau 0.8: -0.037 (paired t-test p = 0.24; uncertainty higher in 5/10 seeds, lower in 5/10)
- tau 1.0: -0.000 (paired t-test p = 1.00; uncertainty higher in 2/10 seeds, lower in 6/10)

## Reading

- Uncertainty knocking is no better than random knocking with the same number of knocks at any tau.
- Accuracy follows the number of pseudo-labels: about 0.41-0.46 with 20-30 labels, 0.555 with about 80, 0.58-0.61 with about 340.
- Ceramic stays near 0 with audio labels and reaches 0.83 with true labels; the teacher is 0.365 on ceramic, so label noise is the bottleneck.
- Full image (Bfull, 10 seeds) vs crop (B, 3 seeds): 0.58 vs 0.61, not distinguishable with these seeds.
- Seeds 0-2 of the tau 0.8 uncertainty runs reproduce round 1's A exactly.

Files: `round*/<run>.json` (configuration, per-seed summary, learning curve, per-episode log, probe schedule), `round*/run.log`.

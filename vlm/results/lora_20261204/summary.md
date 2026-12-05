# LoRA student with the new wrist camera, 2026-12-04

Online learning with `lora.py`: Qwen3-VL-2B, LoRA rank 8 on the language model's q/k/v/o plus a linear head; the vision encoder and Qwen's own weights stay frozen. Crop view, cue strength 1.0 (0.5 in its own section below), new wrist camera (commit 40308c3). The stream is 2000 cups, each seen once in a seeded order. Test and val are 200 cups each (50 per material, dataset seeds 2000 and 3000) and always balanced; val is only watched during training.

On a knock, the student gets one clip from the teacher's test-object recordings (`--teacher-splits test`, one RealImpact object per material). The teacher's top choice becomes a hard pseudo-label. `--accept-conf 0.25` keeps every label; the code default stays 0.5. Every 20 cups the student takes 30 AdamW steps of batch 8, drawn from all labels so far. Val and test are evaluated every 50 cups, vision only.

"test (last 500)" is the mean test accuracy of the 10 evaluations after cup 1500 (cups 1550 to 2000), which smooths the jumps between evaluations. Each evaluation scores 200 cups, so these means are multiples of 0.0005; they are given with four decimals, because three decimals would round some exact halves up and others down. "final test" is the accuracy after cup 2000.

Streams:

- balanced: `cups_s2_cam2_cs1.00`, 500 cups per material.
- imbalanced: glass 1400, ceramic, metal and plastic 200 each, the first cups by index (`--stream-mix glass=1400,ceramic=200,metal=200,plastic=200`). The 900 extra glass cups were rendered with the same stream seed (`dataset.py --only-material glass`). The 501 re-rendered cups that overlap the balanced set matched it pixel for pixel. Test and val are the balanced sets.

Rules:

- true label on every cup: `--probe always --labels gt`, the ceiling.
- audio label on every cup: `--probe always --labels audio_hard`. Same cups, order and knock clips as the true-label run of the same stream (checked per cup); only the labels differ.
- `matched_random`: first an uncertainty run that knocks when the student's entropy is at least 0.5 (nats; the maximum is ln 4 = 1.39). Then a fresh student knocks at random cups, with the same number of knocks in every 50-cup block. For these runs only the random student's per-cup log and adapter are saved; for the uncertainty student the file keeps its curve and summary. To save the uncertainty student of imbalanced seed 0, it was run again alone (`mixunc_s0`, `--probe uncertainty --tau 0.5`). The rerun repeats the uncertainty part of `mix_s0` exactly: all 41 evaluation points, the summary and every training loss (60 updates) are identical. The balanced seed 0 uncertainty student was saved by the standalone run `cam2/unc05`.

Teacher accuracy on the knock clips: ceramic 0.86, glass 0.99, metal 1.00, plastic 1.00. When knocking every cup, the teacher was right on 1926 of 2000 cups (balanced) and 1966 of 2000 (imbalanced).

## Results (seeds 0 and 1)

| stream | rule | seed | knocks | random knocks c/g/m/p | label accuracy | test (last 500) | val (last 500) | final test | ceramic | glass | metal | plastic |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| balanced | true label on every cup | 0 | 2000 |  | 1.000 | **0.9415** | 0.9430 | 0.930 | 0.98 | 1.00 | 0.92 | 0.86 |
| balanced | audio label on every cup | 0 | 2000 |  | 0.963 | **0.9160** | 0.9260 | 0.900 | 0.89 | 1.00 | 0.90 | 0.88 |
| balanced | uncertainty (entropy >= 0.5) | 0 | 188 |  | 0.973 | **0.9190** | 0.9110 | 0.930 | 0.98 | 0.98 | 0.81 | 0.90 |
| balanced | matched random | 0 | 188 | 47/48/54/39 | 0.968 | **0.8875** | 0.8835 | 0.880 | 0.97 | 1.00 | 0.90 | 0.68 |
| balanced | uncertainty (entropy >= 0.5) | 1 | 162 |  | 0.975 | **0.9190** | 0.8970 | 0.925 | 0.97 | 0.98 | 0.79 | 0.93 |
| balanced | matched random | 1 | 162 | 39/42/34/47 | 0.938 | **0.8290** | 0.8350 | 0.830 | 0.85 | 0.99 | 0.67 | 0.81 |
| imbalanced | true label on every cup | 0 | 2000 |  | 1.000 | **0.9065** | 0.9155 | 0.925 | 0.98 | 1.00 | 0.83 | 0.82 |
| imbalanced | audio label on every cup | 0 | 2000 |  | 0.983 | **0.9205** | 0.9045 | 0.945 | 0.99 | 1.00 | 0.87 | 0.83 |
| imbalanced | uncertainty (entropy >= 0.5) | 0 | 100 |  | 0.950 | **0.8515** | 0.8635 | 0.855 | 0.93 | 0.98 | 0.86 | 0.64 |
| imbalanced | matched random | 0 | 100 | 11/69/15/5 | 0.950 | **0.6815** | 0.6605 | 0.730 | 0.88 | 1.00 | 0.78 | 0.07 |
| imbalanced | uncertainty (entropy >= 0.5) | 1 | 100 |  | 0.980 | **0.8880** | 0.8635 | 0.900 | 0.98 | 1.00 | 0.74 | 0.84 |
| imbalanced | matched random | 1 | 100 | 13/69/7/11 | 0.970 | **0.7275** | 0.6865 | 0.750 | 0.82 | 1.00 | 0.28 | 0.81 |

The per-material columns are test accuracy (last 500).

Uncertainty minus matched random, test (last 500):

- balanced: +0.0315 (seed 0), +0.0900 (seed 1)
- imbalanced: +0.1700 (seed 0), +0.1605 (seed 1)

## Where the knocks went (seed 0)

Knocks per material over the whole stream, and how often the student's own vision guess was already right on the knocked cups (at the moment of the knock).

| stream | stream cups c/g/m/p | rule | knocks | ceramic | glass | metal | plastic | vision right on knocked cups | wrong labels |
|---|---|---|---|---|---|---|---|---|---|
| balanced | 500/500/500/500 | uncertainty (`cam2/unc05`) | 188 | 47 | 35 | 42 | 64 | 0.53 | 5 |
| balanced | 500/500/500/500 | matched random (`bal_s0`) | 188 | 47 | 48 | 54 | 39 | 0.76 | 6 |
| imbalanced | 200/1400/200/200 | uncertainty (`mixunc_s0`) | 100 | 18 | 32 | 20 | 30 | 0.49 | 5 |
| imbalanced | 200/1400/200/200 | matched random (`mix_s0`) | 100 | 11 | 69 | 15 | 5 | 0.80 | 5 |

- On the imbalanced stream, glass is 70% of the cups but only 32% of the uncertainty knocks. Plastic is 10% of the cups and gets 30 uncertainty knocks, against 5 random knocks; plastic test accuracy (last 500) is 0.64 with uncertainty knocking and 0.07 with random knocking.
- On the balanced stream, uncertainty knocking also shifts knocks toward plastic (64 against 39), and plastic test accuracy (last 500) is 0.90 against 0.68.
- Uncertainty knocks land on cups the student would get wrong: its own guess was right on about half of them (0.53 and 0.49), against 0.76 and 0.80 for random knocks.
- In both uncertainty runs the five wrong labels are the teacher's known errors: four ceramic cups heard as glass and one glass cup heard as plastic.

## Reading

- Uncertainty knocking beats random knocking with the same number of knocks on every seed. It wins by much more on the imbalanced stream. There, random knocking spends 69 of 100 knocks on glass, which the student already gets right (glass test 1.00). The minority material with the fewest knocks then collapses: plastic drops to 0.07 with 5 knocks (seed 0), and metal to 0.28 with 7 knocks (seed 1).
- Uncertainty knocking labels 5 to 9 percent of the cups and ends 1.9 to 5.5 points below the true-label ceiling. On the balanced stream it is 0.9190 against 0.9415, with 188 and 162 knocks. On the imbalanced stream it is 0.8515 and 0.8880 against 0.9065, with 100 knocks.
- Audio labels on every cup end close to true labels on every cup: 0.9160 against 0.9415 (balanced) and 0.9205 against 0.9065 (imbalanced). The teacher's errors show up where they are concentrated. On the balanced stream 69 ceramic cups (14% of ceramic) were labelled glass, and ceramic test accuracy drops from 0.98 to 0.89. On the imbalanced stream 17 ceramic cups (8.5%) were labelled glass, and ceramic does not drop (0.99). The other wrong labels are glass cups labelled plastic (5 and 17).
- On the balanced stream, uncertainty knocking with 188 knocks matches audio labels on every cup (0.9190 against 0.9160). On the imbalanced stream, 100 uncertainty knocks end below it (0.8515 and 0.8880 against 0.9205).
- Even with true labels on every cup, the imbalanced stream ends below the balanced one (0.9065 vs 0.9415). The loss is mostly metal and plastic, which have 200 stream cups each.
- The uncertainty part of balanced seed 0 reproduces the earlier standalone run (`cam2/unc05.json`) exactly, at all 41 evaluation points.
- There are two seeds per rule, and seeds differ by up to 6 points (balanced random: 0.8875 vs 0.8290). Read the direction of the results, not the exact sizes.

## Soft audio labels (balanced stream, cue 1.0, seed 0)

`--labels audio_soft` trains on the teacher's probability vector instead of its top choice. `--target-temperature 0.5` squares the probabilities and renormalises them, which makes them sharper. The always-knock runs use the same cups, order and clips as the hard-label and true-label runs; only the form of the label differs.

The teacher's probabilities are flat. Its mean soft label (ceramic/glass/metal/plastic) is 0.35/0.29/0.17/0.19 on ceramic cups, 0.28/0.44/0.16/0.12 on glass, 0.19/0.14/0.58/0.09 on metal and 0.15/0.12/0.12/0.61 on plastic. On the 74 cups whose top choice is wrong, the top probability is 0.30 to 0.36 (10th to 90th percentile); on right ones it averages 0.50.

| rule | labels | knocks | label accuracy | test (last 500) | val (last 500) | final test | ceramic | glass | metal | plastic |
|---|---|---|---|---|---|---|---|---|---|---|
| every cup | true | 2000 | 1.000 | **0.9415** | 0.9430 | 0.930 | 0.98 | 1.00 | 0.92 | 0.86 |
| every cup | audio, hard | 2000 | 0.963 | **0.9160** | 0.9260 | 0.900 | 0.89 | 1.00 | 0.90 | 0.88 |
| every cup | audio, soft T 1.0 | 2000 | 0.963 | **0.9455** | 0.9335 | 0.940 | 0.96 | 1.00 | 0.92 | 0.91 |
| every cup | audio, soft T 0.5 | 2000 | 0.963 | **0.9400** | 0.9450 | 0.950 | 0.96 | 1.00 | 0.95 | 0.85 |
| uncertainty (entropy >= 0.5) | audio, hard | 188 | 0.973 | **0.9190** | 0.9110 | 0.930 | 0.98 | 0.98 | 0.81 | 0.90 |
| uncertainty (entropy >= 0.5) | audio, soft T 1.0 | 2000 | 0.963 | **0.9455** | 0.9335 | 0.940 | 0.96 | 1.00 | 0.92 | 0.91 |
| uncertainty (entropy >= 0.5) | audio, soft T 0.5 | 1705 | 0.956 | **0.9480** | 0.9430 | 0.955 | 0.98 | 1.00 | 0.92 | 0.89 |

Label accuracy is the share of knocked cups whose top teacher choice is right.

- Soft labels remove the damage of the teacher's errors. With a knock on every cup, soft labels reach 0.9455 (T 1.0) and 0.9400 (T 0.5), against 0.9160 with hard labels and 0.9415 with true labels. Ceramic goes from 0.89 back to 0.96. A wrong hard label says "100% glass"; the soft label of the same cup is close to half ceramic, half glass, and averaged over the ceramic cups ceramic still comes first (0.35 against 0.29).
- With the uncertainty rule, soft labels teach the student the teacher's flat probabilities, so its own entropy stays high and it keeps knocking. At T 1.0 its entropy never falls below 0.84 (mean about 1.23 in every quarter of the stream): it knocks all 2000 cups, and the run is identical to the always-knock soft run (same curve at all 41 points). At T 0.5 it knocks 1705 cups (85%) and reaches 0.9480. With hard labels the entropy of most cups is below 0.01 after the first 200 cups, and the rule knocks 188 cups (9%).
- Soft labels give the best accuracy, hard labels with the uncertainty rule the fewest knocks. Getting both needs a knock rule that does not use the student's own entropy as is.

## Cue strength 0.5 (balanced stream, seed 0)

Dataset `cups_s2_cam2_cs0.50`: the same cups as the cue-1.0 set (same colours, sizes and per-cup noise), with every material's cue means pulled halfway toward the mean of the four materials (`simulation/cups/make_cups.py`). Its test images match `cups_s1_cam2` at cue 0.5 pixel for pixel. All other settings as at cue 1.0. Hard audio labels.

| rule | knocks | label accuracy | test (last 500) | val (last 500) | final test | ceramic | glass | metal | plastic |
|---|---|---|---|---|---|---|---|---|---|
| true label on every cup | 2000 | 1.000 | **0.8205** | 0.8310 | 0.835 | 0.90 | 1.00 | 0.77 | 0.61 |
| audio label on every cup | 2000 | 0.963 | **0.7945** | 0.8120 | 0.795 | 0.78 | 0.98 | 0.80 | 0.61 |
| uncertainty (entropy >= 0.5) | 352 | 0.966 | **0.7905** | 0.8050 | 0.820 | 0.84 | 1.00 | 0.79 | 0.54 |
| matched random | 352 | 0.957 | **0.7710** | 0.7715 | 0.815 | 0.86 | 1.00 | 0.64 | 0.58 |

- The ceiling drops from 0.9415 to 0.8205. The materials are still separable from their true cue values (`meta.json`): a linear classifier on all six cues scores 0.990 at cue 0.5 (1.000 at cue 1.0). What changes is that no single group of cues is enough any more: surface cues alone (shininess, specular, alpha, brush) give 0.920 (0.995 at cue 1.0), thicknesses alone 0.805 (0.950). Plastic, which needs several cues together, falls the most (0.61 even with true labels).
- The uncertainty rule knocks more when vision is harder: 352 cups (18%) against 188 at cue 1.0. It knocks 88% of the first 100 cups and 6% of the last 100.
- Measured as the share of the learnable range, (accuracy − 0.25) / (ceiling − 0.25): uncertainty knocking reaches 95% (97% at cue 1.0), audio labels on every cup 95%, matched random 91%.
- With audio labels on every cup, ceramic drops again (0.90 to 0.78), from the same teacher errors as at cue 1.0. With 352 knocks, the uncertainty rule matches knocking every cup (0.7905 against 0.7945), as at cue 1.0 (0.9190 against 0.9160).

## Compared with 2026-11-21 (`../lora_20261121`)

| | 2026-11-21 | 2026-12-04 |
|---|---|---|
| camera | old wrist camera | new wrist camera (commit 40308c3) |
| stream | 480 cups | 2000 cups |
| audio teacher | before commit 07681c3 | retrained (commit 07681c3) |
| knock clips | valid and test objects | test objects only |
| teacher accuracy on the clips, c/g/m/p | 0.365 / 0.54 / 1.00 / 1.00 | 0.86 / 0.99 / 1.00 / 1.00 |
| accept threshold | 0.5 | 0.25 (every label kept) |
| label accuracy of the kept labels | 0.85 to 0.91 | 0.94 to 0.98 |
| true label on every cup | 0.863 (3 seeds) | 0.9415 (1 seed) |
| audio label on every cup | 0.613 (crop, 3 seeds) | 0.9160 (1 seed) |
| uncertainty tau 0.5 vs matched random | 0.555 vs 0.556 (10 seeds) | 0.9190 vs 0.8875 (seed 0), 0.9190 vs 0.8290 (seed 1) |

- Most of the jump comes from the labels. This is inferred: no run changed only this one thing. In November, true labels on every cup reached 0.863 while audio labels reached 0.613. Ceramic stayed near 0 with audio labels, because the teacher was right on 36.5% of the ceramic clips. Now the teacher is right on 96 to 98% of the clips, so its labels are almost the true labels.
- The ceiling also rose from 0.863 to 0.9415. Both the 4x longer stream and the new camera could have caused this; they changed together, so the two effects cannot be told apart.
- In November uncertainty knocking tied with random knocking; now it wins. A likely reason (inferred): the student was most unsure about ceramic and glass, and those were the materials the old teacher got wrong or the 0.5 gate rejected. November's label accuracy was 0.853 with uncertainty knocking and 0.890 with random knocking. Knocking the cups the student was unsure about returned the worst labels. With a teacher that is right on every material, those knocks pay off.
- Caveat: the teacher's 96 to 98% holds for the four test objects the simulator plays, one per material. Its seed search used test accuracy as the stopping criterion (`audio/README.md`). On its validation objects it scored ceramic 0.73 and glass 0.02 (a bowl) in our check on 2026-12-04. These results show the method with a near-perfect teacher. Its five wrong labels in balanced seed 0 (uncertainty) follow the teacher's known errors: four ceramic heard as glass and one glass heard as plastic.

## Files

- `cam2/gt.json` and `cam2/unc05.json`: balanced stream, seed 0, true labels on every cup and the uncertainty rule alone, with per-cup logs. The run log is `cam2/run.log`.
- `stream_mix/bal_s0.json`, `bal_s1.json`, `mix_s0.json` and `mix_s1.json`: `matched_random` runs. `stream_mix/mixgt_s0.json` is the imbalanced true-label run. `stream_mix/mixunc_s0.json` is the imbalanced uncertainty rerun of seed 0, with its per-cup log. `stream_mix/balalways_s0.json` and `mixalways_s0.json` are the audio-label-on-every-cup runs (balanced and imbalanced). `stream_mix/run.log` also covers the glass render, the pixel check and the soft-label runs.
- `soft/balsoft_s0.json` and `balsoft05_s0.json`: soft labels on every cup (T 1.0 and 0.5). `soft/balsoftunc_s0.json` and `balsoftunc05_s0.json`: uncertainty rule with soft labels (T 1.0 and 0.5).
- `cue05/gt.json` (true labels on every cup), `cue05/always.json` (audio labels on every cup), `cue05/matched.json` (`matched_random`; the uncertainty run is its `matched_to`) and `cue05/run.log` (dataset render, checks and runs).
- Each result file holds the configuration, the summary, the learning curve (test and val every 50 cups, per material) and the per-cup log of the saved student.
- The adapters (about 13 MB each) are not in the repo but on [Google Drive](https://drive.google.com/drive/folders/1NiuhWPYFUAVVpBXU_MozQlG1z2cLG03_?usp=drive_link): one folder per condition with a `README.txt`. The saved student is the one after cup 2000, so it matches the "final test" column.
- Not in the repo: the live metrics (`*.metrics.jsonl`, training loss per step). They are also in wandb, project `knock2see`.

Code: commit 8d49392 on top of 40308c3. It adds:

- the val split (`dataset.py --val-per-material`);
- live metrics (`lora.py --metrics`, `metrics_log.py`, `scripts/wandb_follow.py`);
- `lora.py --stream-mix` and `dataset.py --only-material`;
- knocks from the test objects only by default (`--teacher-splits test`).

The audio-label-on-every-cup, soft-label and cue-0.5 runs used commits 6ab6545 and 586d674, which have the same training code.

Hardware: RTX 5070 Ti, peak GPU memory 10.5 GB. A `matched_random` run took about 25 min and a true-label run about 16 min.

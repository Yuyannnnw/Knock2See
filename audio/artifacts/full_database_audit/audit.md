# Soft teacher: full-database audit

Fixed database simulation audit; includes training data; not an unseen-audio benchmark.

Sampling assumption: Uniform recordings conditional on material; overall metrics weight each of four materials equally.

Checkpoint: `artifacts/audio_teacher.pt`; temperature: 1.096825.

All 8,000 active WAVs were verified against manifest hashes; backup WAVs are excluded.

## Mean probabilities under material-conditioned sampling

| True material | P(ceramic) | P(glass) | P(metal) | P(plastic) | Top-1 | Top-2 |
|---|---:|---:|---:|---:|---:|---:|
| ceramic | 70.79% | 11.90% | 12.86% | 4.45% | 84.10% | 99.95% |
| glass | 18.69% | 67.50% | 8.19% | 5.62% | 90.75% | 97.90% |
| metal | 4.57% | 3.74% | 88.58% | 3.11% | 100.00% | 100.00% |
| plastic | 2.42% | 1.45% | 1.97% | 94.15% | 99.80% | 99.80% |

## By split

| Split | Clips | Top-1 | Top-2 | NLL | Brier |
|---|---:|---:|---:|---:|---:|
| train | 6400 | 98.92% | 99.94% | 0.1927 | 0.0635 |
| valid | 800 | 63.00% | 94.62% | 0.7697 | 0.4387 |
| test | 800 | 82.25% | 100.00% | 0.3868 | 0.1932 |

## Simulator-specific diagnostics

Ceramic/glass share a family; metal and plastic each form their own family.

25%, 50%, and 80% are descriptive review thresholds, not fitted acceptance criteria.

| Material | Clips | Mean family probability | Outside-family top-1 | P(true) <25% | Wrong with confidence >=80% |
|---|---:|---:|---:|---:|---:|
| all | 8000 | 87.90% | 118 (1.47%) | 147 (1.84%) | 58 (0.73%) |
| ceramic | 2000 | 82.69% | 65 (3.25%) | 20 (1.00%) | 0 (0.00%) |
| glass | 2000 | 86.18% | 49 (2.45%) | 123 (6.15%) | 58 (2.90%) |
| metal | 2000 | 88.58% | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| plastic | 2000 | 94.15% | 4 (0.20%) | 4 (0.20%) | 0 (0.00%) |

## Objects ranked by lowest mean plausible-family probability

| Object | Split | Clips | Mean P(true) | Mean family probability | Outside-family top-1 |
|---|---|---:|---:|---:|---:|
| 79_LargeSwanCeramic | train | 228 | 61.02% | 66.98% | 64 |
| 64_CeramicMug | valid | 200 | 33.28% | 68.90% | 1 |
| 43_IronMortar | train | 200 | 70.97% | 70.97% | 0 |
| 6_Bowl | valid | 200 | 20.46% | 75.25% | 46 |
| 78_CeramicCup | test | 200 | 34.68% | 75.94% | 0 |
| 59_stand | train | 267 | 56.15% | 78.21% | 0 |
| 3_CeramicKoiBowl | train | 229 | 81.05% | 83.98% | 0 |
| 51_ShellPlate | train | 267 | 73.37% | 84.02% | 0 |
| 37_PiePan | train | 200 | 84.17% | 84.17% | 0 |
| 23_PurpleScoop | train | 229 | 84.82% | 84.82% | 0 |
| 17_IronSkillet | valid | 200 | 85.53% | 85.53% | 0 |
| 94_GlassGoblet | train | 266 | 69.11% | 85.72% | 0 |
| 65_PitcherCeramic | train | 228 | 77.00% | 85.90% | 0 |
| 74_FlowerPotLargeCeramic | train | 228 | 79.00% | 86.06% | 0 |
| 96_Bowl | train | 266 | 80.49% | 89.11% | 0 |
| 90_MetalLadle | test | 200 | 89.30% | 89.30% | 0 |
| 92_MetalSpatula | train | 200 | 89.71% | 89.71% | 0 |
| 62_Pot_Hexagonal | train | 229 | 87.72% | 89.86% | 0 |
| 86_MetalHoledSpoon | train | 200 | 90.49% | 90.49% | 0 |
| 93_GreenGoblet | test | 200 | 74.19% | 90.74% | 2 |
| 61_PlanterCeramic | train | 229 | 87.20% | 91.06% | 0 |
| 60_SkullCup | train | 267 | 75.86% | 91.80% | 1 |
| 19_Pan | train | 200 | 91.91% | 91.91% | 0 |
| 35_MeasuringCup | train | 229 | 92.57% | 92.57% | 0 |
| 10_bowl | train | 229 | 86.85% | 92.86% | 0 |
| 22_Cup | train | 267 | 80.28% | 93.02% | 0 |
| 67_IronPlate | train | 200 | 93.74% | 93.74% | 0 |
| 50_PlasticBowl | train | 228 | 93.93% | 93.93% | 3 |
| 91_MetalSpoon | train | 200 | 94.31% | 94.31% | 0 |
| 97_PlasticScoop | valid | 200 | 94.66% | 94.66% | 0 |
| 100_Frisbee | test | 200 | 95.17% | 95.17% | 0 |
| 89_MetalSpatula | train | 200 | 95.66% | 95.66% | 0 |
| 73_PlasticBin | train | 228 | 95.94% | 95.94% | 0 |
| 48_PlasticBowl | train | 229 | 96.46% | 96.46% | 0 |
| 36_SmallMeasuringCup | train | 229 | 96.86% | 96.86% | 1 |
| 49_PlasticBowl | train | 228 | 97.18% | 97.18% | 0 |

## Artifacts and interpretation

- [Interactive full-pool report](report.html)
- [Per-recording evaluation results](predictions.csv)
- [Flagged recordings](flagged_predictions.csv): review candidates, not automatic exclusions.
- [Complete summary](summary.json), including distributions, quantiles, flags and split breakdowns.
- [Per-object summary](per_object.json)
- Split reports: [train](train/report.html), [validation](valid/report.html), [test](test/report.html).

No recordings were filtered or changed. These descriptive probabilities do not establish calibration.

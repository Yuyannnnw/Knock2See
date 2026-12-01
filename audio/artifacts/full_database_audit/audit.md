# Soft teacher: full-database audit

Fixed database simulation audit; includes training data; not an unseen-audio benchmark.

Sampling assumption: Uniform recordings conditional on material; overall metrics weight each of four materials equally.

Checkpoint: `artifacts/audio_teacher.pt`; temperature: 1.000000.

All 8,000 active WAVs were verified against manifest hashes; backup WAVs are excluded.

## Mean probabilities under material-conditioned sampling

| True material | P(ceramic) | P(glass) | P(metal) | P(plastic) | Top-1 | Top-2 |
|---|---:|---:|---:|---:|---:|---:|
| ceramic | 54.42% | 15.17% | 17.00% | 13.41% | 94.25% | 99.95% |
| glass | 27.26% | 41.82% | 16.94% | 13.98% | 89.80% | 96.65% |
| metal | 16.30% | 12.71% | 59.65% | 11.34% | 100.00% | 100.00% |
| plastic | 15.04% | 11.80% | 12.27% | 60.90% | 99.80% | 99.80% |

## By split

| Split | Clips | Top-1 | Top-2 | NLL | Brier |
|---|---:|---:|---:|---:|---:|
| train | 6400 | 99.33% | 99.94% | 0.5932 | 0.2728 |
| valid | 800 | 68.75% | 91.50% | 0.9669 | 0.5126 |
| test | 800 | 96.25% | 100.00% | 0.7343 | 0.3659 |

## Simulator-specific diagnostics

Ceramic/glass share a family; metal and plastic each form their own family.

25%, 50%, and 80% are descriptive review thresholds, not fitted acceptance criteria.

| Material | Clips | Mean family probability | Outside-family top-1 | P(true) <25% | Wrong with confidence >=80% |
|---|---:|---:|---:|---:|---:|
| all | 8000 | 64.80% | 50 (0.62%) | 178 (2.23%) | 0 (0.00%) |
| ceramic | 2000 | 69.59% | 34 (1.70%) | 1 (0.05%) | 0 (0.00%) |
| glass | 2000 | 69.08% | 12 (0.60%) | 173 (8.65%) | 0 (0.00%) |
| metal | 2000 | 59.65% | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| plastic | 2000 | 60.90% | 4 (0.20%) | 4 (0.20%) | 0 (0.00%) |

## Objects ranked by lowest mean plausible-family probability

| Object | Split | Clips | Mean P(true) | Mean family probability | Outside-family top-1 |
|---|---|---:|---:|---:|---:|
| 43_IronMortar | train | 200 | 45.24% | 45.24% | 0 |
| 23_PurpleScoop | train | 229 | 49.42% | 49.42% | 0 |
| 37_PiePan | train | 200 | 53.76% | 53.76% | 0 |
| 17_IronSkillet | valid | 200 | 56.36% | 56.36% | 0 |
| 35_MeasuringCup | train | 229 | 57.85% | 57.85% | 0 |
| 90_MetalLadle | test | 200 | 58.18% | 58.18% | 0 |
| 64_CeramicMug | valid | 200 | 31.48% | 59.52% | 1 |
| 97_PlasticScoop | valid | 200 | 59.57% | 59.57% | 0 |
| 92_MetalSpatula | train | 200 | 59.85% | 59.85% | 0 |
| 50_PlasticBowl | train | 228 | 59.99% | 59.99% | 3 |
| 86_MetalHoledSpoon | train | 200 | 60.32% | 60.32% | 0 |
| 100_Frisbee | test | 200 | 60.55% | 60.55% | 0 |
| 79_LargeSwanCeramic | train | 228 | 48.81% | 61.57% | 33 |
| 19_Pan | train | 200 | 61.78% | 61.78% | 0 |
| 78_CeramicCup | test | 200 | 34.34% | 63.18% | 0 |
| 59_stand | train | 267 | 36.14% | 63.39% | 0 |
| 48_PlasticBowl | train | 229 | 64.37% | 64.37% | 0 |
| 73_PlasticBin | train | 228 | 65.01% | 65.01% | 0 |
| 36_SmallMeasuringCup | train | 229 | 65.47% | 65.47% | 1 |
| 51_ShellPlate | train | 267 | 44.26% | 65.53% | 0 |
| 49_PlasticBowl | train | 228 | 65.66% | 65.66% | 0 |
| 91_MetalSpoon | train | 200 | 65.91% | 65.91% | 0 |
| 67_IronPlate | train | 200 | 66.16% | 66.16% | 0 |
| 6_Bowl | valid | 200 | 20.55% | 67.25% | 9 |
| 94_GlassGoblet | train | 266 | 43.29% | 68.17% | 0 |
| 89_MetalSpatula | train | 200 | 68.97% | 68.97% | 0 |
| 96_Bowl | train | 266 | 48.26% | 69.09% | 0 |
| 3_CeramicKoiBowl | train | 229 | 60.41% | 70.12% | 0 |
| 74_FlowerPotLargeCeramic | train | 228 | 56.86% | 70.64% | 0 |
| 65_PitcherCeramic | train | 228 | 55.17% | 70.74% | 0 |
| 93_GreenGoblet | test | 200 | 44.34% | 72.01% | 2 |
| 22_Cup | train | 267 | 47.52% | 73.37% | 0 |
| 62_Pot_Hexagonal | train | 229 | 64.98% | 73.72% | 0 |
| 60_SkullCup | train | 267 | 45.55% | 74.12% | 1 |
| 61_PlanterCeramic | train | 229 | 64.99% | 75.84% | 0 |
| 10_bowl | train | 229 | 67.30% | 78.84% | 0 |

## Artifacts and interpretation

- [Interactive full-pool report](report.html)
- [Per-recording evaluation results](predictions.csv)
- [Flagged recordings](flagged_predictions.csv): review candidates, not automatic exclusions.
- [Complete summary](summary.json), including distributions, quantiles, flags and split breakdowns.
- [Per-object summary](per_object.json)
- Split reports: [train](train/report.html), [validation](valid/report.html), [test](test/report.html).

No recordings were filtered or changed. These descriptive probabilities do not establish calibration.

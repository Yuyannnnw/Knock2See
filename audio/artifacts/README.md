# Selected audio teacher artifacts

`audio_teacher.pt` is the selected calibrated teacher. It retains the exact model
weights and temperature from `audio_teacher_v5_soft.pt`. The checkpoint's stored
training paths and output filename were updated to the canonical layout.
`audio_teacher.provenance.json` records original/current checkpoint hashes and
the verification of unchanged weights and configuration.

| File or directory | Meaning |
|---|---|
| `audio_teacher.pt` | Model weights, preprocessing, classes, fitted temperature, arguments and split membership |
| `audio_teacher.pt.metrics.json` | Epoch history, best validation metrics and training configuration |
| `audio_teacher.eval.json` | Test evaluation after temperature calibration |
| `audio_teacher.provenance.json` | Checkpoint rename/path migration record |
| `distributions/` | Test probabilities: `summary.json`, `predictions.csv`, interactive `report.html` |
| `full_database_audit/` | All 8,000 predictions, checksums, split/object analysis and review flags |

In `full_database_audit/`, start with [audit.md](full_database_audit/audit.md).
`summary.json` contains overall metrics, per-material distributions, per-split
summaries, threshold definitions, and checkpoint/manifest hashes. `per_object.json`
contains all 36 objects. `predictions.csv` contains per-recording evaluation results; each path is
relative to `audio/data/realimpact`. `flagged_predictions.csv` lists review
candidates without deleting or excluding anything. `train/`, `valid/`, and
`test/` hold their own summaries, CSVs and HTML reports.

The simulator uses `full_database_audit/predictions.csv` as its runtime frozen-teacher
cache. After a successful knock it selects a same-material WAV from any dataset split
and retrieves that clip's four probabilities. It checks the checkpoint and manifest
hashes in `summary.json`, matches the prediction's waveform hash to the manifest,
and validates the selected WAV. No live teacher inference is required by simulation.
Keep this cache, the checkpoint, and the recording pool together; do not ignore or
remove them as disposable simulation output. See
[knock audio feedback](../../simulation/README.md#knock-audio-feedback).

`mean_probabilities` averages each predicted class probability over recordings
with the stated true material. It is not a confusion-matrix row or a calibration
guarantee. Top-2 includes a clip when the true material is among its two highest
probabilities. NLL and Brier assess probability error; lower is better.

Training history and `best_selection` are measured before post-training temperature
calibration. Standalone evaluation and probability reports apply the fitted
temperature. Full-database results include the 6,400 training recordings and
describe the fixed simulator pool, rather than performance on new sounds.

The checkpoint and reports are included in the repository's intended contents. The commands in
[audio/README.md](../README.md) regenerate the reports from the checkpoint.
Re-auditing requires a new output directory. Regenerate reports after any change to
weights, temperature, preprocessing, or source audio.

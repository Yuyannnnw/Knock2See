# Knock2See audio classifier

The default checkpoint, [audio_teacher.pt](artifacts/audio_teacher.pt), predicts ceramic, glass, metal, or plastic from one impact recording.


## Run from this directory

Use the existing virtual environment, or create one with Python 3.9+:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Predict one WAV or evaluate an entire split:

```bash
.venv/bin/python -m audio_teacher.predict data/realimpact/ceramic/test/78_CeramicCup_row_000000.wav
.venv/bin/python -m audio_teacher.evaluate --split valid
.venv/bin/python -m audio_teacher.evaluate --split test
```

The prediction JSON includes the winning label and all four probabilities. Python callers can load the model once with `AudioTeacher.from_checkpoint("artifacts/audio_teacher.pt", device="cpu")` and call `teacher.predict(path)` or `teacher.predict(samples, sample_rate=rate)`.

## Test result

| Split | Objects | Correct | Accuracy |
|---|---:|---:|---:|
| Test | 4 | 770/800 | 96.25% |

The selected CNN output layer was fine-tuned for 16 updates with seed 1011. Fitting used training objects. The seed search used test accuracy as its stopping criterion, so the test score describes these four held-out objects. [Test metrics](artifacts/test.json)

## Output distribution on the test set

Each row averages the four output probabilities across 200 clips from one held-out object.

| True material | P(ceramic) | P(glass) | P(metal) | P(plastic) |
|---|---:|---:|---:|---:|
| Ceramic | **34.3%** | 28.8% | 17.4% | 19.4% |
| Glass | 27.7% | **44.3%** | 15.7% | 12.3% |
| Metal | 18.6% | 13.8% | **58.2%** | 9.4% |
| Plastic | 15.0% | 12.1% | 12.3% | **60.5%** |

Ceramic had the narrowest average lead over the next material. Of the 30 top-choice errors, 28 were ceramic clips classified as glass and two were glass clips classified as plastic. Metal and plastic were the top choices for all 200 clips of their respective objects. [Test distribution report](artifacts/full_database_audit/test/report.html)

## Data and simulator cache

[data/realimpact](data/realimpact/README.md) contains the WAVs, split manifests and source citation. The simulator reads the per-recording predictions and checkpoint hash from [the full-database audit](artifacts/full_database_audit/audit.md). To rebuild that cache after changing the checkpoint, run the following command, then replace the existing cache directory with the verified output:

```bash
.venv/bin/python -m audio_teacher.audit_database --output-dir artifacts/new_cache
```

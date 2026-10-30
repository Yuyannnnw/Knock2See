# Audio teacher

The audio teacher maps a one-second impact recording to probabilities for
`ceramic`, `glass`, `metal`, and `plastic`, in that order. The selected model is
[`artifacts/audio_teacher.pt`](artifacts/audio_teacher.pt). It is the calibrated,
loss-selected model previously named `audio_teacher_v5_soft.pt`; renaming changes
only stored paths, not learned weights, preprocessing, or temperature.

The intended simulator first chooses a material, samples a recording uniformly
from that material's 2,000 RealImpact clips, and uses that clip's probability
vector. Ceramic/glass ambiguity is acceptable. The full-pool audit measures this
fixed-database use case and includes training recordings; it is not an unseen-object
benchmark. Matcha is retained as a small external comparison dataset.

## Layout

```text
audio/
├── README.md
├── pyproject.toml
├── requirements.txt                 # tested core package versions
├── requirements-matcha.txt          # optional full augmentation
├── audio_teacher/                  # model, preprocessing, inference and tools
├── data/
│   ├── realimpact/                  # 8,000 active WAVs, manifests and citation
│   └── matcha/                     # 79 original stereo WAVs
└── artifacts/
    ├── README.md
    ├── audio_teacher.pt
    ├── audio_teacher.pt.metrics.json
    ├── audio_teacher.eval.json
    ├── audio_teacher.provenance.json
    ├── distributions/              # test-split probabilities/report
    └── full_database_audit/         # waveform checks, flags and split/object reports
```

Virtual environments, bytecode, and package metadata are excluded from Git.
The checkpoint, evaluation reports, dataset manifests, and RealImpact WAVs are
included in the repository's intended contents.

## Environment

Run all commands below from `Knock2See/audio`. The existing environment can be
used directly with `.venv/bin/python`; activation is optional.

For a fresh environment (Python 3.9 or later):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .
```

The tested core uses PyTorch/TorchAudio 2.8.0, NumPy 2.0.2, and SoundFile 0.13.1.
Inference and default light augmentation need no SoX augmentation package.
`--augmentation full` additionally needs `requirements-matcha.txt` and the shared
`libsox.so` library. Keep torch and torchaudio versions aligned.

## Predict a recording

```bash
.venv/bin/python -m audio_teacher.predict \
  data/realimpact/ceramic/test/78_CeramicCup_row_000000.wav
```

The checkpoint defaults to `artifacts/audio_teacher.pt`; override it with
`--checkpoint PATH`. Prediction defaults to CPU; `--device cuda` is available
with a suitable PyTorch installation. Output is JSON containing the winning
label, all four probabilities, confidence, entropy, normalized entropy, and
the gap between the two largest probabilities.

Python API:

```python
from audio_teacher import AudioTeacher

teacher = AudioTeacher.from_checkpoint("artifacts/audio_teacher.pt", device="cpu")
prediction = teacher.predict("data/matcha/ceramic/test/Clip_1.wav")
print(prediction.probabilities)
# Arrays are supported too: teacher.predict(samples, sample_rate=48000)
```

Load the teacher once and reuse it. The wrapper freezes weights, uses evaluation
mode, and automatically applies the checkpoint's temperature. Do not calibrate
the returned probabilities a second time.

## Evaluation and reports

Evaluate the retained model on the 800-recording test split:

```bash
.venv/bin/python -m audio_teacher.evaluate \
  --split test --device cpu --output artifacts/audio_teacher.eval.json
```

Generate per-recording probabilities and an interactive test report:

```bash
.venv/bin/python -m audio_teacher.distributions \
  --split test --output-dir artifacts/distributions
```

Audit the entire active recording pool, checking waveform integrity and comparing
probabilities across materials, splits, and physical objects:

```bash
.venv/bin/python -m audio_teacher.audit_database \
  --output-dir artifacts/full_database_audit_new
```

The audit requires a fresh output directory. The shipped audit is at
[`full_database_audit/audit.md`](artifacts/full_database_audit/audit.md).
It verifies exactly 8,000 active recordings, unique waveform hashes, the
1,600/200/200 per-material split quotas, object separation, and agreement between
batch inference and the single-clip API. Backup folders are not sampled.

For an external Matcha check:

```bash
.venv/bin/python -m audio_teacher.evaluate --data-root data/matcha --split test
```

Matcha audio differs from the processed RealImpact signals. The retained teacher
performed poorly on Matcha ceramic/glass; it is intended for the fixed RealImpact
pool, not arbitrary microphone recordings.

## Training and selected checkpoint

To repeat the selected configuration into a new checkpoint:

```bash
.venv/bin/python -m audio_teacher.train \
  --data-root data/realimpact \
  --output artifacts/audio_teacher_retrained.pt \
  --epochs 300 --batch-size 8 --learning-rate 0.0003 --patience 20 \
  --normalization peak --peak-target 0.5 --crop-mode onset \
  --augmentation light --selection-metric loss --scheduler plateau \
  --validation-fold 0 --seed 7 --calibrate --skip-test
```

Training refuses to overwrite an existing checkpoint or its metrics file.
The default output is `artifacts/audio_teacher.pt`, so use a new output name
when the selected model is already installed. `--skip-test` leaves test evaluation
to a separate command. Matcha has no validation directory, so training on Matcha
uses a seeded, class-stratified recording split from its training files.

The retained run used Adam, batch size 8, learning rate 0.0003, light augmentation,
and a ReduceLROnPlateau scheduler (factor 0.5, patience 5). Training stopped after
22 epochs; epoch 2 had the lowest validation loss. Temperature calibration searched
61 logarithmically spaced values from 0.25 to 4 on validation data and selected
**1.0968250036239624**. Calibration computes `softmax(logits / temperature)`.
`--no-calibrate` disables it; `--selection-metric macro_f1` is available for
hard-label experiments. Training still uses cross-entropy in either case.
Exact arguments and training membership are stored in the checkpoint; the
metrics JSON contains the complete epoch history. Repeated runs may differ
across devices and software environments.

The frontend selects channel 0, resamples to 22,050 Hz, takes the first second
with right-zero-padding if needed, and peak-normalizes to 0.5. `onset` preserves
the beginning; it does not detect or realign a delayed impact. The CNN uses a
128-bin log-mel spectrogram (FFT 1024, hop 512), four convolution/pooling blocks,
and dense layers. Saved settings are authoritative when loading a checkpoint.

## Current results

| Pool | Recordings | Top-1 | Top-2 | NLL | Brier (sum over classes) |
|---|---:|---:|---:|---:|---:|
| Train | 6,400 | 98.92% | 99.94% | 0.1927 | 0.0635 |
| Validation | 800 | 63.00% | 94.62% | 0.7697 | 0.4387 |
| Test | 800 | 82.25% | 100.00% | 0.3868 | 0.1932 |
| Full database | 8,000 | 93.66% | 99.41% | 0.2698 | 0.1140 |

Allowing ceramic/glass interchangeability, 118/8,000 recordings predict outside
their permitted material family. Of those, 64 are from `79_LargeSwanCeramic` and
46 from `6_Bowl`. No outside-family winning prediction has confidence >=80%.
Another 58 glass-bowl recordings confidently predict ceramic. Review the full
probability vectors instead of treating top-1 accuracy as the only criterion.
There is only one validation and one test object per material; these development
splits and calibrated outputs do not establish broad generalization.

## Code map

| Module | Purpose |
|---|---|
| `config.py`, `model.py` | Serialized audio/model settings and Matcha CNN |
| `audio.py`, `data.py` | Waveform preprocessing, augmentation and loading |
| `inference.py`, `predict.py` | Frozen API and single-WAV command |
| `train.py` | Training, checkpoint selection and temperature fitting |
| `evaluate.py` | Confusion matrix and class metrics |
| `distributions.py` | Probability summaries, CSV and HTML report |
| `audit_database.py` | Complete recording-pool integrity audit and evaluation reports |

See [data/README.md](data/README.md) for the retained datasets,
[RealImpact documentation](data/realimpact/README.md) for provenance and split
details, and [artifacts/README.md](artifacts/README.md) for saved output semantics.

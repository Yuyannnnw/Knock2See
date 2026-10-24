# Audio Teacher

The Knock2See audio teacher is an impact-sound classifier for **ceramic, glass,
metal, and plastic**.
This component adapts the CNN architecture and audio-augmentation pipeline from
the [Matcha Agent project](https://github.com/xf-zhao/Matcha-agent), specifically
its released
[`Sound/sound_module.py`](https://github.com/xf-zhao/Matcha-agent/blob/4b198ba531136ef0adeaca3c3ac94b2a732dafd1/Sound/sound_module.py).
It adds correct sample-rate conversion, deterministic inference, and
validation-based checkpoint selection.

## Component layout

```text
audio/
├── audio_teacher/   # Python package: model, training, and inference
├── data/matcha/     # WAV dataset
├── artifacts/       # trained checkpoints and metrics
├── tests/           # automated tests
├── pyproject.toml
└── requirements*.txt
```

## 1. Set up the environment

First enter the audio component from the Knock2See root. Run all commands in
this README from that directory:

```bash
cd audio
```

Use Python 3.9–3.12 with the pinned dependencies. For a new CPU environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e '.[matcha,dev]'
```

The original pitch-shift and reverberation augmentations require **shared
`libsox.so`**. Install `libsox-dev` on Debian/Ubuntu, or `sox` from conda-forge in
a conda environment. A command-line SoX executable alone may not provide this
shared library. TorchAudio 2.9 removed the APIs used by these augmentations;
the tested version is 2.8.0. For GPU training, install a matching CUDA-enabled
PyTorch/TorchAudio pair instead of the CPU wheels.

If `audio/.venv` already exists on this machine, activate it from the `audio`
directory with:

```bash
source .venv/bin/activate
```

The existing local environment includes a user-local SoX library and configures
it on activation. SoX deprecation messages from TorchAudio 2.8 are expected.

## 2. Prepare the data

The included dataset defaults to `data/matcha` and contains:

| Material | Original train | Test |
|---|---:|---:|
| ceramic | 25 | 5 |
| glass | 19 | 5 |
| metal | 7 | 2 |
| plastic | 13 | 3 |

For another dataset, use either directory convention:

```text
dataset/<material>/train/*.wav
dataset/<material>/valid/*.wav
dataset/<material>/test/*.wav
```

or:

```text
dataset/train/<material>/*.wav
dataset/valid/<material>/*.wav
dataset/test/<material>/*.wav
```

Use the exact class names `ceramic`, `glass`, `metal`, and `plastic`. Do not mix
layouts. WAV files can be mono or multichannel and can have different sample
rates. The loader selects channel 0, resamples to 22,050 Hz, and crops or
right-pads to 22,050 samples (one second). No peak normalization is applied.

Every provided split must contain all four classes. `valid` and `test` are
optional. Without `valid`, a seeded, material-stratified 20% of training files
becomes validation data. For the included data, this gives 51 train, 13 validation,
and 15 test files. Each class needs at least two training files for automatic
splitting.

For repeated knocks on an object, keep every recording of that object in the
same split. The automatic split operates on files and does not infer object IDs;
provide explicit object-disjoint train/valid/test directories for future datasets.
Recordings should contain one impact near the beginning, since evaluation takes
the first second. Longer recordings are truncated.

## 3. Train the classifier yourself

Start a fresh training run on the included dataset:

```bash
python -m audio_teacher.train \
  --data-root data/matcha \
  --output artifacts/my_matcha_project.pt \
  --epochs 300 \
  --batch-size 8 \
  --learning-rate 0.001 \
  --seed 7 \
  --device cpu
```

Training starts from random initialization; it does not resume from existing
weights. Omitting `--device` automatically selects CUDA when available. With no
arguments, training uses `data/matcha` and writes
`artifacts/matcha_project.pt`.

The trainer uses ordinary cross-entropy and Adam, without weight decay, label
smoothing, or a learning-rate scheduler. Training applies a random early crop and
Matcha's original augmentation sequence: resized crop, polarity inversion,
noise, gain, high/low-pass filtering, delay, pitch shift, and reverb. Validation,
testing, and inference use a deterministic crop starting at sample 0 and no
augmentation.

Each epoch prints training and validation loss/accuracy as JSON. The checkpoint
with the **lowest validation loss** is saved. The test split is evaluated only
after checkpoint selection. Training writes:

- `artifacts/my_matcha_project.pt`: best model, preprocessing settings, class
  names, split file lists, and training arguments.
- `artifacts/my_matcha_project.pt.metrics.json`: complete epoch history and final
  test metrics, when a test split exists.

Optional flags:

- `--patience 20`: stop after 20 epochs without validation-loss improvement;
  default `0` runs all requested epochs.
- `--val-fraction 0.2`: validation fraction when no explicit `valid` split exists.
- `--calibrate`: fit a probability temperature on validation data after training;
  disabled by default. The included 13-file validation set is small for calibration.
- `--no-augment`: disable augmentation for an ablation or a quick diagnostic.

Inspect all options with `python -m audio_teacher.train --help`.

## 4. Evaluate the saved classifier yourself

Evaluate the checkpoint from your own training run:

```bash
python -m audio_teacher.evaluate \
  --checkpoint artifacts/my_matcha_project.pt \
  --data-root data/matcha \
  --split test \
  --device cpu \
  --output artifacts/my_matcha_project.eval.json
```

Evaluation loads the saved configuration and weights; it does not retrain or
require SoX augmentation. The report includes:

- Accuracy and number correct.
- Macro F1 and per-class precision, recall, F1, and support.
- Confusion matrix: rows are true classes and columns are predicted classes.
- Negative log likelihood, mean confidence, and mean entropy.

The class order is always `ceramic, glass, metal, plastic`. The automatically
created validation subset is stored in checkpoint metadata rather than written
as new directories; use the training metrics for its recorded validation scores.
The evaluation CLI discovers directories for the requested split.

The test set is small and does not have verified object-disjoint metadata, so
treat its metrics as an initial baseline rather than a final benchmark.

## 5. Use the frozen audio teacher

Classify one WAV from the command line:

```bash
python -m audio_teacher.predict path/to/knock.wav \
  --checkpoint artifacts/my_matcha_project.pt \
  --device cpu
```

Or use the Python API:

```python
import soundfile as sf
from audio_teacher import AudioTeacher

teacher = AudioTeacher.from_checkpoint("artifacts/matcha_project.pt", device="cpu")
probabilities = teacher.predict_proba("knock.wav")
print(teacher.classes)  # ('ceramic', 'glass', 'metal', 'plastic')

result = teacher.predict("knock.wav")
print(result.label, result.probabilities)
print(result.confidence, result.entropy, result.normalized_entropy, result.margin)

# In-memory samples require their actual recording sample rate:
waveform, rate = sf.read("knock.wav", dtype="float32")
probabilities = teacher.predict_proba(waveform, sample_rate=rate)
```

The teacher loads once, freezes all weights, and uses evaluation mode. Confidence
is the maximum softmax probability, entropy is in nats, normalized entropy divides
by log(4), and margin is the top-two probability difference.

## Architecture and tests

The model has 24,774 parameters: a 128-bin power mel spectrogram (`n_fft=1024`,
hop 512), dB conversion, input BatchNorm, four Conv/BatchNorm/ReLU/MaxPool/Dropout
blocks with channels 16→32→32→32, then Linear(32,32), BatchNorm, ReLU,
Dropout(0.5), and Linear(32,4). Pooling kernels are (3,2), (3,2), (3,3), (3,3).
The default one-second input is required to produce the expected pooled shape.

Run the test suite with:

```bash
python -m pytest -q
```

## Citation

If you use this audio component, please cite the Matcha Agent project and its
paper:

```bibtex
@misc{zhao2023chat,
  title         = {Chat with the Environment: Interactive Multimodal Perception Using Large Language Models},
  author        = {Xufeng Zhao and Mengdi Li and Cornelius Weber and Muhammad Burhan Hafez and Stefan Wermter},
  year          = {2023},
  eprint        = {2303.08268},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO}
}
```

- Project: [xf-zhao/Matcha-agent](https://github.com/xf-zhao/Matcha-agent)
- Paper: [arXiv:2303.08268](https://arxiv.org/abs/2303.08268)

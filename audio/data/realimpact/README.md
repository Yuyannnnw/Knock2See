# RealImpact recording pool

Knock2See's curated **8,000-recording, 36-object** pool, formerly `realimpact_v5`,
is the dataset used by the selected calibrated
[`audio_teacher.pt`](../../artifacts/audio_teacher.pt). Cleanup renamed the
directory and simplified metadata without changing active waveform samples,
class labels, object assignments, or split membership.

## Counts and layout

| Material | Training objects / clips | Validation object / clips | Test object / clips |
|---|---:|---|---|
| Ceramic | 7 / 1,600 | `64_CeramicMug` / 200 | `78_CeramicCup` / 200 |
| Glass | 6 / 1,600 | `6_Bowl` / 200 | `93_GreenGoblet` / 200 |
| Metal | 8 / 1,600 | `17_IronSkillet` / 200 | `90_MetalLadle` / 200 |
| Plastic | 7 / 1,600 | `97_PlasticScoop` / 200 | `100_Frisbee` / 200 |
| Total | 28 / 6,400 | 4 / 800 | 4 / 800 |

Each material contributes exactly 2,000 clips. No physical object crosses splits.
WAVs use `<material>/<train|valid|test>/<object_id>_row_<source_row>.wav`.
The row suffix identifies the original recording-array row, not an ordinal in
this subset. The complete 36-object plan is in [objects.csv](objects.csv).


## Sources and signal preparation

Sources: [RealImpact](https://samuelpclarke.com/realimpact/), its
[released object list](https://github.com/samuel-clarke/RealImpact/blob/fca2bd6cbb7e9f96ac61328d2a0d51594bf01987/dataset/object_names.txt),
and [ObjectFolder-Real physical-material table](https://www.objectfolder.org/objectfolder-real-download).
Ceramic/glass map directly, iron/steel map to metal, and plastic/polycarbonate
map to plastic; wood is excluded. Manifests retain both source and project labels.

Per-object archives at
`https://downloads.cs.stanford.edu/viscam/RealImpact/<object_id>.zip`
contain `preprocessed/deconvolved_0db.npy`, aligned with `vertexID.npy` and
`micID.npy`. These 48 kHz recordings are **hammer-force-deconvolved microphone
signals**. Each WAV contains the first 48,000 samples of a selected row,
resampled with TorchAudio to one-second, 22,050 Hz mono 32-bit FLOAT audio.
Saved samples are neither peak-normalized nor clipped and may exceed ±1;
the teacher peak-normalizes to 0.5 during inference.

Selection varies by object and impact vertex; [clips.csv](clips.csv) specifies
the exact source rows, vertex/microphone IDs, and archive URLs. Most training
objects cover two vertices, including all seven ceramic objects;
`94_GlassGoblet` and `43_IronMortar` each cover one. Validation `6_Bowl` and
test `78_CeramicCup` use two vertices with 100/100 and 167/33 clips, respectively.

Archives are accessed through HTTP byte ranges; full ZIPs are not retained and
whole-member ZIP CRCs are not verified. The local audit checks decoded float32
waveform SHA-256 hashes against the manifest. WAVs occupy about 706 MB total,
excluding metadata.

## Retained files

| File | Contents |
|---|---|
| [clips.csv](clips.csv) | 8,000 paths, object/source/project labels, split, original array/row, vertex/microphone IDs, float32 SHA-256, peak/RMS and archive URL |
| [objects.csv](objects.csv) | 36 objects, source/project labels, split, clip count, vertex count and archive URL |
| [audit.json](audit.json) | Counts, unique hashes, object separation, waveform properties and manifest hash |
| [CITATION.bib](CITATION.bib) | Original dataset attribution |
| Four material directories | Active WAVs grouped by train/valid/test |


## Simulator use and evaluation

For a successful simulated knock, the simulator samples uniformly from the cup's
material-matched 2,000 recordings across all splits and returns the selected WAV
with its cached frozen-teacher probabilities. See
[knock audio feedback](../../../simulation/README.md#knock-audio-feedback). The
[full audit](../../artifacts/full_database_audit/audit.md) validates WAVs and
reports per-object and per-split probabilities; the [audio guide](../../README.md)
provides training, prediction, and report commands.

The 8,000 clips include correlated microphone observations of 36 objects, so
they are not independent objects or strikes. Validation and test each contain
one object per material, with no objects shared across splits. These are project
development splits, not an official RealImpact benchmark. Full-pool performance
includes training clips and describes the simulator's recording pool; it does
not establish generalization to new objects or arbitrary microphones.

## Citation

Cite Clarke et al., **RealImpact: A Dataset of Impact Sound Fields for Real
Objects**, CVPR 2023, pp. 1516–1525, using [CITATION.bib](CITATION.bib).
The [official paper](https://openaccess.thecvf.com/content/CVPR2023/html/Clarke_RealImpact_A_Dataset_of_Impact_Sound_Fields_for_Real_Objects_CVPR_2023_paper.html)
describes the original dataset. This subset and its splits are Knock2See choices;
source attribution remains with the original authors.

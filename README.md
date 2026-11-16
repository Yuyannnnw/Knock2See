# Knock2See

Knock2See studies material recognition from camera images and robot-generated
impact sounds. The current implementation includes a frozen audio teacher,
a Franka tabletop simulator, scripted skills, and a unified episode interface.
Vision-language model integration is the next step.

## Project structure

```text
Knock2See/
├── audio/          # working impact-sound material classifier
├── vlm/            # future vision-language model component
└── simulation/     # Franka simulation, cups, skills and knock audio
```

The implemented audio teacher is [`audio/artifacts/audio_teacher.pt`](audio/artifacts/audio_teacher.pt).
It returns probabilities for ceramic, glass, metal, and plastic. The current
simulator samples a recording matching the knocked cup's material from the fixed
8,000-clip [`audio/data/realimpact`](audio/data/realimpact/README.md) pool across
train, validation, and test. It returns that recording's saved frozen-teacher
probabilities and provides browser audio playback.

See [`audio/README.md`](audio/README.md) for setup, prediction, training,
evaluation, model details, and the full-database audit. See
[`simulation/README.md`](simulation/README.md) for the browser cup selector,
Pick/Knock/Sort skills, and audio feedback. The
[unified Python episode interface](simulation/EPISODES.md) provides policy-safe
observations, episode evaluation, and private logs. VLM integration remains planned.

## Start here

- [Simulation setup and browser controls](simulation/README.md): choose cups, run skills,
  and hear material-matched recordings.
- [Complete Python/CLI episodes](simulation/EPISODES.md): policy-safe RGB/audio observations,
  action limits, evaluation, and private JSONL/image logs.
- [Audio model and dataset](audio/README.md): inference, training, provenance, and reports.

The browser runs individual skills in its own simulation. Managed episodes and episode
logging currently run through Python/CLI, not through the browser console.
Generated cups, simulation logs/images, GIFs, and virtual environments are not committed;
the selected audio checkpoint, recording pool, and prediction cache are tracked inputs.

# Knock2See

Knock2See recognizes objects and materials from camera, audio, and simulated
sensor data.

## Project structure

```text
Knock2See/
├── audio/          # working impact-sound material classifier
├── vlm/            # future vision-language model component
└── simulation/     # future simulation and synthetic-data component
```

The implemented audio teacher is [`audio/artifacts/audio_teacher.pt`](audio/artifacts/audio_teacher.pt).
It returns probabilities for ceramic, glass, metal, and plastic. The current
simulator design samples a recording from the chosen material in the fixed
8,000-clip [`audio/data/realimpact`](audio/data/realimpact/README.md) pool, then
runs the teacher on that recording to obtain material probabilities.
The separate Matcha dataset is retained for comparison.

See [`audio/README.md`](audio/README.md) for setup, prediction, training,
evaluation, model details, and the full-database audit. Visual and simulation
components remain placeholders.


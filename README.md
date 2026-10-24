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

The audio teacher is currently the implemented component. See
[`audio/README.md`](audio/README.md) for setup, training,
evaluation, and single-WAV inference commands.


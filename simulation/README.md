# Simulation

Placeholder for the future simulation component. The current design chooses a
material, samples a recording uniformly from its 2,000 clips in
[`audio/data/realimpact`](../audio/data/realimpact/README.md), and returns the
selected recording's four-class probabilities by running the audio teacher.

The recording pool includes all three dataset splits, so simulator-pool
performance includes training examples.
See the [audio guide](../audio/README.md) for model inference examples;
no standalone simulator has been implemented in this directory yet.


# VLM

Placeholder for the future vision-language model component. No VLM inference,
fine-tuning, or cross-episode training loop is implemented yet.

The integration point is the existing [Knock2SeeEnv episode interface](../simulation/EPISODES.md):

- `reset()` returns RGB observations without audio or material labels.
- `step(action)` executes shared Pick/Knock/Sort skills and returns filtered observations.
- Successful knocks expose frozen-teacher probabilities in the order `ceramic`, `glass`,
  `metal`, `plastic`, using the verified per-recording [audio cache](../audio/artifacts/README.md).
- Initial and pre-knock RGB images remain separate from the acoustic feedback.
- `allow_knock=False` supports vision-only evaluation.

A future policy should consume only the wrapper's public observations and filtered `info`.
Private logs, `get_episode_result()`, cup/clip filenames, and the browser's debugging state
contain privileged information and must not be passed to the VLM. The browser currently
runs individual skills independently of the episode wrapper.

Run the [scripted episode demo](../simulation/EPISODES.md#run-the-demonstration) to exercise
the integration interface before replacing action selection with a VLM.

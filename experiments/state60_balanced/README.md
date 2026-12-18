# Earlier normalized-reward experiment

This step keeps the [60-state encoder](../state60/state_definition.json) and three timing actions.
It changes the reward to negative cycle-average queue divided by a training-only fixed-time reference.
Each denominator has a floor of one vehicle.

Training completed 1800 episodes, 200 per traffic group, with gamma 0.95 and alpha 0.1.
Epsilon starts at 1, decays by 0.997 per episode, and floors at 0.05.
The dataset has 45 training, 45 validation, and 18 reserved test cases.
All runs last one hour from empty, with jam teleport recovery disabled.

Checkpoint selection minimizes the worst group percentage queue change against fixed-time control.
Ties use mean percentage change, throughput, and an earlier episode.
Episode 1260 was selected: three groups improved and six did not.
The largest queue regression was 5.726%; improving all nine groups was not achieved.

Read [scenario_results.csv](results/validation/scenario_results.csv),
[best_checkpoint_validation.csv](results/validation/best_checkpoint_validation.csv),
and [settings.json](results/settings.json).
Cases are equally weighted within groups; group maximum wait is the largest across cases.
Negative queue change means improvement.

This model became the starting point for the arrival-aware experiments.
The [main README](../../README.md) describes the later final controller and its results.

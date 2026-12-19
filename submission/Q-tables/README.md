# Saved Q-tables

This folder contains **earlier models**, not the final report's selected controller.

| File | Model |
| --- | --- |
| q_table.npy | Original 81 × 3 table |
| q_table_200_episodes.npy | Original 200-episode checkpoint |
| q_table_400_episodes.npy | Continued 400-episode checkpoint |
| q_table_600_episodes.npy | Continued 600-episode checkpoint |
| q_table_multidemand_v2_best.npy | Earlier 256 × 3 mixed-demand model |

Each table must be loaded with its matching state encoder and action set.
The original viewer and evaluate.py expect the legacy model format.
Q-values estimate future reward; they are not direct queue measurements.

The **final 1260 × 7 policy** is
[experiments/state_fine_actions/results/qualified_controller.npy](../experiments/state_fine_actions/results/qualified_controller.npy).
Use the Agent and Environment from that experiment, with exploration and learning disabled.

See the [final experiment guide](../experiments/state_fine_actions/README.md) for inference
and the [main README](../README.md) for its validation results.

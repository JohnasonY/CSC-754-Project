# Earlier 256-state results

This experiment trains one 256 × 3 table on all nine demand/pattern groups.
Each approach has four queue categories, using cutoffs 1.5, 3.5, and 5.5.
It completed 360 episodes, 40 per group, and selected episode 360 on 18 validation cases.

Training uses alpha 0.1, gamma 0.95, and epsilon 1.0 decaying by 0.99 to 0.05.
Runs start empty, last 3600 seconds, and disable jam teleport recovery.
The reward is negative cycle-average total queue, before the later reward normalization.

| File | Contents |
| --- | --- |
| [best_checkpoint_validation.csv](best_checkpoint_validation.csv) | All 18 matched cases and traffic metrics |
| [best_checkpoint_summary.csv](best_checkpoint_summary.csv) | Nine group summaries |
| [checkpoint_selection.csv](checkpoint_selection.csv) | Four checkpoint comparisons |
| [settings.json](settings.json) | Completion, selection, and hashes |
| [verification.json](verification.json) | Independent integrity checks |

Means give cases equal weight. Group maximum wait is the largest across cases.
Waiting time includes departed unfinished vehicles, but excludes insertion delay.
The 18 test cases remained reserved.

This is a development result on a different validation set.
The [main README](../../README.md) reports the later 1260 × 7 controller.

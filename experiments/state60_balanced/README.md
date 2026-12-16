# Balanced 60-state experiment

Run from the project root:

```powershell
.\.venv\Scripts\python.exe -m experiments.state60_balanced.training
```

This is a fresh 60x3 table using the unchanged encoder/environment from
`experiments/state60/state.py`. Earlier experiments are preserved. No graphs
are generated. The runner refuses to overwrite an existing experiment.

## Changed objective

Each training cycle receives the negative mean total incoming queue divided by
a fixed reference queue for its demand/pattern group. The reference is the mean
fixed-time queue over that group's five training variants, using representative
training seeds. References never use validation outcomes. The denominator has
a floor of one vehicle. This makes relative queue costs comparable across the
nine groups; it does not directly optimize maximum individual waiting time.

Checkpoint selection minimizes the **largest percentage queue change** versus
fixed-time across the nine validation groups. Lower is better. Negative changes
mean improvement. Ties prefer lower mean percentage change, then higher mean
throughput, then an earlier checkpoint. A group is improved only if its mean
queue is strictly below baseline; matching baseline is not counted as improvement.
`all_nine_improved` reports the result without treating an overall gain as success
for every group.

## Training and data

- 1800 episodes: 200 episodes per group; each group's five training variants
  appears 40 times, with shuffled nine-group blocks.
- Learning rate 0.1, discount 0.95; epsilon starts at 1, multiplies by 0.997 per
  episode and floors at 0.05. One checkpoint every 180 episodes.
- The 45 training routes are identical to the preceding experiment. Each full
  episode starts empty, lasts 3600 seconds and uses 100-second signal cycles.
- Validation expands the earlier 18 cases to 45 by adding three distinct traffic
  variants per group. There are now five cases per group. All checkpoints use
  the same validation files and SUMO seeds.
- The 18 final-test routes are prepared but unexecuted during selection.
- Automatic jam teleport recovery is disabled. Insertion backlog and unfinished
  demand are retained in the case-level output so queue reductions can be assessed
  alongside throughput.

The observation remains (overall queue category, relative NS/EW imbalance,
previous timing plan). Total-queue cutoffs: 10,18,30. Relative-imbalance boundaries:
-0.3,-0.1,+0.1,+0.3. Exact +/-0.1 is balanced; exact +/-0.3 is weakly biased.
Reset state is (0,2,0). The training seed is 20261216; episode SUMO seeds are
10001-11800. Validation and test seeds are separate.

## Folders and CSVs

- `state.py`, `state_definition.json`: unchanged state and its definition.
- `training.py`: preparation, reward scaling, training and validation orchestration.
- `data/training`, `data/validation`, `data/test`: native route/configuration pairs.
- `data/manifest.json`: scenario identities, settings and hashes.
- `results/training/baseline_references.csv`, `reward_scales.json`: training-only
  fixed-time measurements and reward denominators.
- `results/training/training.csv`: raw queues, normalized rewards, exploration
  probabilities, actions, scenarios and actual simulation seeds.
- `results/validation/fixed_time.csv`: the 45 matched validation baselines.
- `results/validation/checkpoint_selection.csv`: score and number of improved
  groups for each trained checkpoint. The zero table is a baseline reference,
  not a candidate in learned-checkpoint selection.
- `results/validation/all_checkpoint_cases.csv`, `all_checkpoint_scenarios.csv`:
  individual cases and scenario queue changes for every checkpoint.
- `results/validation/best_checkpoint_validation.csv`: all requested traffic
  metrics, baseline and agent, for each validation case.
- `results/validation/best_checkpoint_summary.csv`: nine scenario rows, explicit
  improvement flags and percentage changes.
- `results/checkpoints`: ten trained tables with exploration RNG metadata.
- `results/best_q_table.npy`, `results/settings.json`: selected model and status.

Average queue is the time-average sum of stopped incoming vehicles over the hour.
Waiting times are cumulative stopped seconds per departed vehicle, including
unfinished trips; the overall mean is vehicle-weighted across incoming roads.
Directional means use each vehicle's incoming direction. Maximum individual wait
is the largest value across a group's cases, not an average of case maxima.
Vehicles not yet inserted are excluded from waiting means and recorded separately.
Throughput counts trips completed within the hour. Case means have equal weight
within a group; all nine groups have equal weight in secondary mean scores.

These are selection-set validation results. They are not fresh final-test evidence
or a guarantee that every scenario or every metric improves in deployment.

## Completed outcome

All 1800 episodes, ten checkpoints and 45 validation cases per checkpoint completed. Episode 1260 was selected by the predeclared worst-scenario rule. Three of nine scenario means improved; six did not. The worst queue regression is 5.726%. The all-nine target was not met. Four of the six regressions are below 0.5%, but they are still classified as regressions.

See results/validation/scenario_results.csv for a compact verdict table and best_checkpoint_validation.csv for all directional waiting-time metrics. Negative queue change means improvement. The previous 60-state model was also frozen-evaluated on these same 45 cases; comparison_with_previous60.csv records both policies on the same inputs. All 38 tests and the independent verification passed. The final test set was not used for performance evaluation.

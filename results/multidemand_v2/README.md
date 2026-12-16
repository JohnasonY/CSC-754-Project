# Fresh mixed-demand training and validation

Run `train_multidemand.py` in a new experiment directory to reproduce this
experiment. The script refuses to overwrite existing training settings.
Dependency: `libsumo==1.28.0`; this experiment uses SUMO 1.28.0.

The model uses thresholds (1.5, 3.5, 5.5), a zero-initialized 256x3 table,
learning rate 0.1, discount 0.95 and epsilon 1.0 multiplied by 0.99 after each
episode, with a 0.05 floor. Forty shuffled blocks contain all nine demand/pattern
groups, giving 360 episodes and 40 episodes per group. Each group's five training
variants appears eight times. Training seeds are recorded per episode.

The existing network is reused. Each episode starts empty and lasts 3600 seconds,
with 100-second control cycles and automatic jam teleport recovery disabled.
The state at each decision uses the preceding cycle's average incoming queues.
Queue samples and trip accounting were checked against the original TraCI
environment before training. The legacy agent and configuration are unchanged.

## CSV outputs

- `best_checkpoint_validation.csv`: 18 matched validation cases, with baseline
  and selected-agent columns for every requested metric.
- `best_checkpoint_summary.csv`: nine demand/pattern groups. Means are taken
  across the two cases, except maximum individual waiting time, which is the
  largest observed value across those cases.
- `checkpoint_selection.csv`: validation scores for episodes 90, 180, 270, 360.
- `validation_all_checkpoints.csv`: individual frozen-agent results for every
  checkpoint, using identical validation cases and seeds.
- `training.csv`: training history, scenario identities and actual SUMO seeds.

## Metric definitions

- `average_queue`: time-average total number of stopped vehicles on all four
  incoming approaches, sampled each second over the complete hour.
- `average_waiting_time`: mean cumulative stopped time in seconds over all
  departed vehicles, including unfinished trips; this is vehicle-weighted across
  the four approaches. Vehicles that have not entered the network are excluded.
- `average_waiting_time_north/south/east/west`: the same measurement grouped by
  the vehicle's incoming direction, including vehicles with zero stopped time.
- `longest_waiting_time`: largest cumulative stopped time of one departed
  vehicle, including unfinished trips, rather than an average of case maxima.
- `completed_trips`: vehicles arriving at their destination within 3600 seconds.
  This is throughput counted as vehicles per simulated hour.
- The detailed CSV also records not-departed and unfinished demand, because
  waiting times alone do not account for vehicles unable to enter the network.

Checkpoints are selected by the lowest mean queue over the same 18 validation
cases, with higher mean throughput and then earlier episode as tie-breakers.
Each demand/pattern group has two cases, so each group has equal weight.
Validation is frozen and greedy: no learning or epsilon decay.

This CSV reports the validation set used to select the checkpoint. It is not an
unbiased final-test estimate. The 18 separately generated test scenarios remain
reserved and unexecuted. No graphs are generated.

Data files and their manifest are under `simulations/multidemand_v2/`.
`settings.json` contains completion status, selection outcome and hashes.
`best_q_table.npy` is a copy of the selected checkpoint. Its native class is
`train_multidemand.Agent`; legacy scripts expect an 81x3 table and should not be
used to load this four-category model.

## Completed result

All 360 episodes and all four checkpoint validations completed. Episode 360 was selected. See verification.json for independent integrity checks.

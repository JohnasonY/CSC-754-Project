# 60-state intersection experiment

Run from the project root:

```powershell
.\.venv\Scripts\python.exe -m experiments.state60.training
```

After training completes, frozen validation can be repeated into a fresh folder:

```powershell
.\.venv\Scripts\python.exe -m experiments.state60.validation --output-dir experiments/state60/results/revalidation
```

The runner refuses to overwrite existing data/results. This experiment has its
own agent, environment, SUMO files, checkpoints and CSVs. The 256-state and
legacy models remain available.

## Organization

- `state.py`: encoder, 60x3 agent and environment with previous-plan history.
- `state_definition.json`: category boundaries, initial state and calibration rationale.
- `training.py`: dataset preparation and the controlled 360-episode experiment.
- `validation.py`: frozen validation worker.
- `calibration/`: development statistics and source hashes used before training.
- `data/training/`: 45 native route/config pairs.
- `data/validation/`: 18 native route/config pairs shared by all checkpoints.
- `data/test/`: 18 reserved pairs, not run during model selection.
- `results/training/`: episode history.
- `results/validation/`: checkpoint scores, best-model metrics and comparison CSVs.
- `results/checkpoints/`: tables at episodes 90, 180, 270 and 360.
- `results/best_q_table.npy`: selected 60x3 table; load with this experiment's Agent.
- `results/settings.json`: run status, hashes, parameters and selection outcome.

## State

The observation summarizes average stopped vehicles across the preceding
100-second cycle. Total queue is the sum of all four approach averages.

Congestion categories are 0 below 10 vehicles, 1 from 10 to below 18, 2 from 18
to below 30, and 3 at 30 or more. The first two cutoffs are rounded midpoints
between development medians at low/medium/high demand. The final cutoff is the
next multiple of five above the stable high-demand 99th percentile, 25.369.
It is an elevated-queue bin, not a measured physical capacity limit.

Relative imbalance is (north + south - east - west) / total queue. It is zero
for an empty network. Categories: 0 below -0.3, 1 from -0.3 to below -0.1,
2 from -0.1 through +0.1, 3 above +0.1 through +0.3, 4 above +0.3. Thus negative
values favor an EW-heavy interpretation and positive values an NS-heavy one.
The +/-0.1 neutral band covers the 90th-percentile absolute balanced ratios
at medium/high demand. Low-demand ratios are noisier; see calibration CSV.
The +/-0.3 outer boundary is a fixed pilot choice for stronger imbalance.

The previous timing plan is 0 balanced, 1 NS-favoring, or 2 EW-favoring. At reset,
the empty observation is (0,2,0), using plan 0 as an initial convention. After
each completed cycle, this component records the action just executed. State
index is 15*congestion + 3*imbalance + previous_plan. There are 4*5*3=60 states.

## Controlled training and validation

This run keeps the previous 256-state experiment's demand files, reward,
training/validation seeds, learning settings and 360-episode schedule. Only the
state representation changes. Route bytes are copied exactly; SUMO config
network paths are adjusted for the new folder depth. Each of the nine groups
(1200/2400/3600 demand x three patterns) receives 40 episodes, using five training
variants eight times each. This isolates the state change before any longer
training or reward experiment.

All simulations last one hour from an empty network, with automatic jam teleport
recovery disabled. Training exploration starts at 1.0, decays by 0.99 per episode
and floors at 0.05. Alpha=0.1 and gamma=0.95. Validation is greedy and frozen.
Mean validation queue selects the checkpoint; ties prefer higher throughput and
then an earlier checkpoint. This is selection-set validation, not a final-test
estimate. The final test set remains unused. No graphs are generated.

## CSV metrics

`best_checkpoint_validation.csv` has one row per paired validation case, including
mean total incoming queue, overall and N/S/E/W mean waiting times, maximum
individual waiting time, throughput, not-departed vehicles and unfinished demand.
Waiting time is cumulative stopped time in seconds for departed vehicles,
including unfinished trips; overall means are vehicle-weighted across roads.
Vehicles not yet inserted are excluded from waiting-time means and recorded
separately. Throughput counts arrivals at destinations within 3600 seconds.
`best_checkpoint_summary.csv` averages the two cases per demand/pattern group;
maximum individual wait uses the maximum across the cases, rather than its mean.

## Completed run

360 episodes completed; episode 360 selected. Mean validation queue: baseline 24.321, previous 256-state model 26.802, new 60-state model 15.885.

Comparison CSVs and the readable 60-row state/action table are under results/validation/. All 35 tests passed; source traffic, episode schedule, seeds and baseline reproduction were checked. The reserved test set remains unused.

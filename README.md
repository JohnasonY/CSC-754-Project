# Reinforcement Learning in Traffic Signal Control

This is a simple guide to the [project report](https://docs.google.com/document/d/1fuK0mr7kL9cy_B_B6s4w-lKPZlHzTAA1I1QM6Hqcymw).
The project compares one Q-learning controller with a fixed-time signal at one SUMO intersection.
The final controller reduces queues and waiting time on average, but does not improve every traffic group.

## Simulation

- SUMO 1.28.0, one-hour runs from an empty network, and one-second measurements.
- A four-way intersection with three incoming lanes east/west and four north/south.
- Junction centers are 200 m apart. Usable lanes are 183.20 m east/west and 186.40 m north/south.
- One passenger-car type, with a maximum speed of 13.89 m/s and sigma 0.5.
- Automatic jam teleport recovery is disabled for the final experiment.
- Demand is 1200, 2400, or 3600 vehicles/hour, with balanced, NS-heavy, or EW-heavy patterns.
- Target road shares are 25/25/25/25%, 35/35/15/15%, or 15/15/35/35% in north/south/east/west order.
  Route variants change these shares slightly and vary arrivals across six 600-second periods.
- Turning shares target 70% straight, 15% left, and 15% right, subject to rounding.

## Final controller

One shared **1260 × 7 Q-table** controls every traffic group. Its five state features are:

| Feature | Categories |
| --- | --- |
| Total queue | Four levels, with cutoffs 10, 18, and 30 stopped vehicles |
| NS/EW queue imbalance | Five levels, with boundaries -0.3, -0.1, +0.1, and +0.3 |
| Previous timing plan | Seven plans |
| Recent arrival volume | Three levels, with cutoffs 1800 and 3000 vehicles/hour |
| NS/EW arrival imbalance | Three levels, with a neutral band from -0.15 to +0.15 |

Queue imbalance is (NS queue - EW queue) / total queue, or zero when empty.
Arrival imbalance uses the same ratio for observed entries.
Arrivals are measured over the last three completed 100-second cycles, using the shorter history during startup.
The policy receives no scenario labels or future demand.

Each action chooses one complete 100-second cycle.
NS/EW normal green seconds are 30/30, 40/20, 20/40, 32/28, 28/32, 35/25, or 25/35.
Every plan retains two 10-second protected-left greens, four 3-second yellows, and four 2-second all-red intervals.

The reward is negative cycle-average total queue divided by a training-only fixed-time reference.
Discount is 0.95. The final training run has 900 episodes, 100 per group.
Exploration starts at 0.15, decays by 0.997 per episode, and floors at 0.03.
The learning rate is max(0.002, 0.01 / sqrt(1 + state-action visits / 50)).

Training expands the previous 540 × 3 controller while keeping its initial greedy choices.
No raw training checkpoint passed the full acceptance rule.
Refinement starts from that expanded previous controller and tests up to 30 row replacements learned by episode 900.
Only changes that improve a training group without worsening another are kept.
**Refinement proposal 4** is the final selected policy.

## Average validation results

The final comparison uses **45 matched validation cases**, five per traffic group.
Each controller uses the same traffic file and SUMO seed. Learning and exploration are disabled.

| Metric | Fixed-time | Q-learning | Change |
| --- | ---: | ---: | ---: |
| Total queue (vehicles) | 27.80 | 16.47 | -40.75% |
| Overall waiting time (s) | 54.08 | 24.49 | -54.71% |
| North waiting time (s) | 64.92 | 26.30 | -59.49% |
| South waiting time (s) | 64.95 | 26.37 | -59.41% |
| East waiting time (s) | 47.24 | 24.65 | -47.83% |
| West waiting time (s) | 46.89 | 24.62 | -47.50% |
| Maximum individual wait per case (s) | 207.67 | 99.91 | -51.89% |
| Completed trips (vehicles/hour) | 2221.47 | 2344.89 | +5.56% |

Change = 100 × (Q-learning - fixed-time) / fixed-time, using unrounded averages.
Cases have equal weight. Lower queues and waits are better; more completed trips are better.

Queue is the total stopped incoming vehicles, sampled each second and averaged over the hour.
Waiting time is cumulative stopped time per vehicle that entered, including unfinished trips and zero-wait vehicles.
It excludes insertion delay and vehicles unable to enter. Overall waiting means are vehicle-weighted within each case.
The maximum-wait row averages the 45 case maxima; group result files instead report the largest wait within each group.
Unfinished demand is scheduled demand minus completed trips, including vehicles waiting to enter.

Five of nine groups had lower mean queues. Low balanced, medium balanced, medium EW-heavy, and high balanced did not.
High EW-heavy demand had the strongest queue gain, 72.560%, and strongly affected the overall averages.
The largest observed individual wait increased in eight groups, despite the lower average of case maxima.

These are validation results used during selection, not an independent final test.
The **18 reserved test cases remain unused**. The study compares one fixed balanced plan at one synthetic intersection.
Future work includes reserved tests, stronger baselines, sharper demand changes, insertion delay, fairness, and neighboring signals.

## Setup and use

Install SUMO 1.28.0 and make its tools available through PATH or SUMO_HOME.
From the project root:

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
```

Start with the saved results; no new training is needed to read the report.
The final policy is [qualified_controller.npy](experiments/state_fine_actions/results/qualified_controller.npy).
Use the Agent and Environment in [the final experiment](experiments/state_fine_actions/README.md).
The older train.py, evaluate.py, demo.py, and Q-table viewer use earlier models and are not the final-policy entry point.

The final experiment runners refuse to overwrite existing experiment folders.
See its README for a small frozen-validation example.

## Files to read

| Location | Purpose |
| --- | --- |
| [Final experiment](experiments/state_fine_actions/README.md) | Final settings, selected policy, and inference example |
| [Case metrics](experiments/state_fine_actions/results/review/case_metrics.csv) | All 45 matched comparisons |
| [Group metrics](experiments/state_fine_actions/results/review/controller_review.csv) | Nine traffic-group results |
| [Selection](experiments/state_fine_actions/results/review/selection.json) | Selected refinement and acceptance decision |
| [Final audit](experiments/state_fine_actions/results/final_audit.json) | Independent replay of the saved policy |
| [Simulation guide](simulations/README.md) | Current traffic files and earlier datasets |
| [Environment guide](environment/README.md) | Cycle simulation and measurement rules |

## Development and related work

Development moved from 81 states to 256, then 60 queue/history states, 540 arrival-aware states, and 1260 states with seven plans.
Earlier experiment READMEs describe their own settings and results; their evaluation sets differ.

The report uses the RL traffic-control survey and Abdulhai et al. for background.
Genders and Razavi support compact observations, IntelliLight combines traffic and phase information,
and Zhang et al. consider queued and approaching vehicles.
The exact five features, thresholds, and arrival window are project choices.
Watkins and Dayan provide the Q-learning rule; PressLight, RESCO, and CoLight support the discussion of rewards, evaluation, and future network control.
Free-access paper links are in the report's References.

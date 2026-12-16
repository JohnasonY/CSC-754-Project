# Single-controller finer timing experiment

Run from the project root:

```powershell
.\.venv\Scripts\python.exe -m experiments.state_fine_actions.training
```

This experiment uses one Q-table and one policy for all traffic. It adds four
timing choices to the current qualified arrival-aware controller. The existing
controller and all earlier results are preserved. No graphs are generated.

## Actions and state

`timing_choices.csv` lists all seven plans. NS/EW normal green times are:

| Action | NS green | EW green |
| ---: | ---: | ---: |
| 0 | 30 | 30 |
| 1 | 40 | 20 |
| 2 | 20 | 40 |
| 3 | 32 | 28 |
| 4 | 28 | 32 |
| 5 | 35 | 25 |
| 6 | 25 | 35 |

Every plan retains two 10-second protected-left greens, four 3-second yellow
phases and four 2-second all-red phases. Every complete cycle remains 100 seconds.

Queue congestion, relative queue imbalance, observed arrival volume and arrival
imbalance retain their previous boundaries and causal 300-second entry window.
The previous-plan feature now identifies the actual seven-way plan. The state
space is 4x5x7x3x3 = 1260 states, with seven actions, inside one controller.
No scenario labels or planned future arrivals are policy inputs.

## Conservative initialization and learning

The incumbent is `experiments/state_arrivals/results/qualified_controller.npy`.
For original previous-plan states, its three Q-values are copied exactly. New
previous-plan states use nearby original-plan priors: 32/28 and 28/32 map to
30/30; 35/25 and 25/35 ties map to their favoring families. This is initialization
only; the actual seven-way previous plan remains observable during learning.

New action priors interpolate the neighboring old green-time action values, then
are capped 0.01 below the best original value. Interpolation is a heuristic, not
a claim that returns are linear in green duration. Initially, no fine action
can displace an old greedy action. Projection is not an RNG-exact training resume.

Training is 900 episodes, 100 per demand/pattern group, with five training variants
per group. Gamma=0.95; alpha=max(0.002,0.01/sqrt(1+state-action visits/50)). Epsilon
starts at 0.15, multiplies by 0.997 each episode and floors at 0.03. Checkpoints
are saved every 90 episodes. The learner/schedule seed is 20261221; episode SUMO
seeds are 40001-40900. Normalized queue reward and training-only reference scales
are retained. Traffic files and validation seeds match the incumbent experiment.

## Acceptance

Protected scenario means are low NS-heavy, low EW-heavy, medium NS-heavy, high
NS-heavy and high EW-heavy. None may have a higher mean queue than the current
qualified model on the same 45 validation cases. The other four means must also
not regress, with at least one strictly improving. The numerical tolerance is
1e-9 vehicles, not a permitted practical regression. Waiting-time, per-direction
waiting, maximum individual waiting and throughput are reported separately.

Among accepted candidates, selection minimizes the worst remaining-four queue
regression against fixed-time control, then their mean change, higher throughput
and an earlier checkpoint. Rejected candidates are diagnostic only. An accepted
table is recommended globally; there is no per-scenario controller routing.

## Organization

- `state.py`: seven timing plans, projection, agent, environment and encoder.
- `selection.py`: five-group protection and remaining-four acceptance.
- `training.py`, `validation.py`: training and frozen validation.
- `state_definition.json`, `timing_choices.csv`: exact state/action specification.
- `data/training`, `data/validation`, `data/test`: native SUMO route/config pairs.
- `results/training`: history, arrival measurements and reward scales.
- `results/validation`: checkpoint scores, complete metrics and scenario verdicts.
- `results/checkpoints`: Q-tables and state-action visit counts.
- `results/best_candidate_q_table.npy`: best qualified or closest diagnostic table.
- `results/accepted_q_table.npy`: created only if a trained checkpoint passes.

Native `.sumocfg` files open representative traffic with the fixed-time program;
the Python controller applies its selected timing during learning/validation.
The network is unchanged. All simulations run one hour from empty with jam
teleport recovery disabled. Reserved test scenarios are not used for performance
selection. Results are validation-selection evidence, not deployment guarantees.

## Training-only conservative refinement

After the fixed 900-episode budget, `refine.py` evaluates at most 30 changed
Q-table rows. Original previous-plan states are prioritized, then rows are ordered
by training visit count. Each proposed row comes from the final episode-900
table, not a validation-selected checkpoint. A row is committed only when all
nine training group mean queues are no worse than the current policy and at
least one improves. Validation outcomes never change this order or commit rule.
Each committed policy is then frozen and checked against the same five-group
protection and remaining-four gate. `review.py` selects one complete qualified
table across trained checkpoints and committed refinements; rejected candidates
remain diagnostics. This procedure cannot guarantee a qualified improvement.

## Completed result

All 900 episodes and ten full 45-case checkpoint evaluations completed. Raw
checkpoints did not satisfy the full gate. The qualified controller is the
training-only refinement at proposal 4, using rows learned by episode 900.
`results/qualified_controller.npy` is one 1260x7 table for every scenario; use
the Agent and Environment in this folder with epsilon zero for inference.
The existing controller files remain unchanged.

Compared with the incumbent, average queues fell 0.760% in medium NS-heavy,
1.768% in medium EW-heavy and 0.933% in high NS-heavy. The other six means
were identical, preserving all five protected groups and all four targets.
This does not mean all four targets now beat fixed-time: low balanced, medium
balanced, medium EW-heavy and high balanced still exceed that baseline.

The selected table was independently replayed over all 45 cases and all eight
requested metrics matched. It used the new 32/28-second normal-green action
193 times in 1620 decisions. The other fine actions are available but were not
chosen by this table on these validation cases. All 51 tests passed.

- `results/review/controller_review.csv`: nine scenario means, protection flags,
  changes versus incumbent/fixed-time and all requested metrics.
- `results/review/case_metrics.csv`: all 45 paired validation cases.
- `results/review/action_usage.csv`: seven-action counts by scenario.
- `results/review/all_trial_checkpoints.csv`: all evaluated policies and gates.
- `results/review/selection.json`, `results/final_audit.json`: final acceptance
  and independent replay evidence. `results/verification.json` covers only raw
  trained checkpoints, before refinement.

Waiting times are cumulative stopped times per departed vehicle, including
unfinished vehicles and excluding insertion delay. The overall mean is weighted
by vehicles across approaches; direction means are reported separately. Scenario
means average five cases. Scenario maximum waiting time is the maximum observed
across those cases, and throughput counts trips completed within the one-hour
simulation. Protection is for queue means on these validation cases, not all
metrics or unseen traffic. No graphs were produced; reserved tests remain unused
for performance selection.

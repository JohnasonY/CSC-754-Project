# Arrival-aware single-controller experiment

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m experiments.state_arrivals.training
```

This experiment uses one Q-table and one policy for every scenario. There is no
runtime controller bank, scenario-label routing, baseline fallback or switching
between old and new agents. Protection is a checkpoint-acceptance test only.
If no candidate qualifies, the previous controller is retained globally.

## Observable state

The existing queue-congestion, queue-imbalance and previous-plan observation is
extended by two arrival features. Vehicles are counted once when SUMO reports
that they have entered an incoming edge. Their actual current road IDs determine
the NS or EW pair. The policy never reads planned departures, route-file demand,
scenario identities or future traffic.

Recent NS and EW entry counts are summed over three completed 100-second cycles.
The first two cycles use their actual shorter observed duration. Counts are
converted to vehicles/hour. Total arrival-volume categories use cutoffs 1800
and 3000, the midpoints of nominal training levels 1200/2400/3600. Relative
arrival imbalance uses (NS-EW)/(NS+EW), with +/-0.15 defining a neutral band;
the directional training designs have nominal imbalance near +/-0.4.

The five state components have 4x5x3x3x3 = 540 combinations. The Q-table is 540x3.
The empty reset state is (0,2,0,0,1). The original queue boundaries are retained:
total queue 10/18/30, and relative queue imbalance +/-0.1 and +/-0.3. All features
describe observations from completed cycles, before the next action is selected.
Insertion backlog is not an observed entry until the vehicle actually enters;
blocked insertion can therefore make measured entry rates underestimate demand.

The native SUMO subscription reads are batched, with queue/reward/trip measurements
checked against the previous environment. Phase timings, action definitions and
traffic physics are unchanged.

## Training

Fresh zero-filled table; 1800 episodes balanced across nine demand/pattern groups.
The 45 training files, 45 validation files and 18 reserved test files reproduce
the preceding balanced experiment's traffic exactly. Every file has a native
route/config pair in data/training, data/validation or data/test.

The training-only fixed-time reward denominators and matched validation baseline
measurements are reused after exact scenario ID, seed and route-hash checks.
Normalized reward is unchanged: negative cycle mean queue divided by the training
reference queue for that group. Validation outcomes never set reward scales.

Alpha decreases with each state/action's visit count:
max(0.005, 0.05/sqrt(1+visits/50)). Gamma=0.95. Epsilon starts at 1, multiplies by
0.997 per episode and floors at 0.05. Training seed=20261218; simulation episode
seeds=20001-21800. All episodes start empty, last 3600 seconds and disable
automatic jam teleport recovery. Frozen validation is greedy without learning.

## Protection and replacement acceptance

The incumbent is experiments/state60_balanced/results/best_q_table.npy (episode
1260). Both policies are compared on the same five validation cases per group.
Protected groups are low NS-heavy, low EW-heavy and high EW-heavy.

A replacement must have mean queue no higher than the incumbent in each protected
group **and** each of the other six groups, with a strict improvement in at least
one of the other six. A 1e-9-vehicle tolerance handles floating-point arithmetic;
it is not a permitted practical regression. Protection concerns average queue;
all requested waiting-time and throughput metrics are reported separately.

Accepted candidates are ranked by the worst percentage baseline regression among
the other six, then their mean change, higher throughput and earlier episode.
Rejected candidates are ranked for diagnosis by maximum incumbent regression,
violation count and remaining-six baseline regression. A rejected diagnostic
candidate is never labeled or saved as an accepted replacement.

## Outputs

- state.py, state_definition.json: the new observation and agent.
- selection.py: the hard protection/acceptance rule.
- training.py: dataset preparation, training and checkpoint validation.
- validation.py: one frozen arrival-aware policy, used by validation workers.
- results/training/training.csv: physical queues, normalized rewards, observed
  NS/EW entry counts, last-window rates, action counts and simulation seeds.
- results/validation/checkpoint_selection.csv: gate results for all ten checkpoints.
- results/validation/all_checkpoint_scenarios.csv: each group's protection status
  and queue changes versus fixed-time and incumbent at every checkpoint.
- results/validation/candidate_validation.csv: all requested case-level metrics.
- results/validation/candidate_summary.csv: nine scenario means, worst individual
  waiting times and gate status for the best accepted or closest rejected candidate.
- results/best_candidate_q_table.npy: diagnostic candidate regardless of acceptance.
- results/accepted_q_table.npy: created **only if** a candidate passes the gate.
- results/settings.json: replacement_accepted and incumbent_retained are explicit.

Maximum individual waiting time is the maximum across a group's five cases,
not an average of maxima. Overall waiting means are vehicle-weighted within a
case and include departed unfinished trips. Vehicles unable to enter are excluded
from waiting-time means and recorded separately. Group means weight cases equally.

These are selection-set validation outcomes, not final-test guarantees. The
reserved test set is not used for performance selection. No graphs are generated.

## Completed overall outcome

The fresh 1800-episode run did not pass protection. The companion 360-episode
conservative fine-tuning trial was followed by training-only state-row refinement.
The bounded refinement considered at most 20 state changes, ordered by training
visit count, from the fixed final 360-episode checkpoint. Updates were committed
only when no training scenario mean queue worsened and at least one improved.
Validation results did not affect update commits; complete retained policies
were evaluated as checkpoints using the original gate. This refinement uses
learned row values and incumbent priors inside **one** final Q-table. At runtime
there is no controller bank or label-based selector.

Proposal 11 qualified after independent replay across all 45 validation cases.
Three protected mean queues are preserved; low EW-heavy improves further by
4.911% versus the incumbent. Medium NS-heavy and high NS-heavy improve by 0.143%
and 4.953% versus incumbent. The other four means are unchanged. Five of nine
scenario means are below fixed-time control, so the strict all-nine-below-baseline
goal remains unmet. These are validation-selection results, not final-test proof.

Use **results/qualified_controller.npy**, described in qualified_controller.json.
The fresh-run results/settings.json describes that rejected trial only; the
consolidated decision is results/review/selection.json.

- results/review/controller_review.csv: nine scenario rows, all requested
  aggregate metrics for fixed-time, incumbent and the qualified controller.
- results/review/case_metrics.csv: all 45 cases with the full metric comparison.
- results/review/all_trial_checkpoints.csv: both training protocols and validated
  refinement snapshots, with acceptance/protection status.
- results/review/reproduction.json: exact saved-artifact replay verification.
- ../state_arrivals_transfer/results/refinement: auditable training proposals,
  retained updates and validation snapshots. Row-update decisions used training
  cases only, and the reserved test set was not used for performance selection.

For inference, instantiate Agent and Environment from
experiments.state_arrivals.state, load results/qualified_controller.npy, and use
select_action(state, training=False). This produces one policy for all traffic.

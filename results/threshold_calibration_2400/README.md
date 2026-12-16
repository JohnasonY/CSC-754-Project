# Queue-threshold calibration

Completed December 15, 2026 (America/New_York). This is an observation-encoding calibration, not agent training or an evaluation of a learned policy. Active configuration, the network, original demands and Q-tables remain unchanged.

## Recommendation

Use **QUEUE_THRESHOLDS = (1.5, 3.5, 5.5)** as the starting four-category encoding for a fresh training pilot. The original proposed (1.5, 3, 5) lost too much medium-demand east-west information. Moving the middle cutoff to 3.5 separates its approximately 2.8-vehicle minor-approach queues from approximately 4.1-vehicle major-approach queues. Moving the upper cutoff to 5.5 preserves more high-demand detail while retaining heavy-pattern separation.

| Category | Preceding-cycle mean stopped vehicles per approach |
| ---: | --- |
| 0 | Below 1.5 |
| 1 | 1.5 to below 3.5 |
| 2 | 3.5 to below 5.5 |
| 3 | 5.5 or more |

Each approach sums all its incoming lanes. These are average stopped-vehicle counts, not traffic-flow rates, lane capacities or a single end-of-cycle sample.

## New measurements and comparison

- Collected 27 new 2,400 vehicles/hour runs: three training patterns x three fixed timing plans x seeds 4200-4202. Each starts empty and runs 3,600 seconds with automatic jam teleport recovery disabled. There are 972 new cycle observations.
- Combined these with 324 existing low-demand observations (one seed per plan) and 1,152 high-demand observations (three seeds per plan plus five additional EW-favoring seeds): 2,448 total cycles.
- Compared legacy bins, the initial proposal, nearby middle cutoffs 3.25/3.5/3.75, upper cutoffs 5.5/6, and one five-category alternative. Full-hour and post-first-15-minute statistics are saved separately; all timing plans are included and the corresponding pattern-matched plans are also summarized.
- All 27 new runs recorded zero teleport starts. All nine pattern-matched runs ended with zero vehicles waiting to enter. The NS-favoring plan on EW-heavy demand left 31-43 vehicles unable to enter; this remains in the analysis rather than being removed.

## Directional information retained

This diagnostic considers cycles where the average NS queue differs from the average EW queue by at least 0.5 vehicle per approach. It asks whether the categorical state retains the sign of that difference. A categorical tie counts as lost information. The sign of queue imbalance is not an optimal-action label.

With pattern-matched plans after the first 15 minutes:

| Demand | Pattern | Original proposal retained direction | Revised proposal retained direction | Revised dominant state |
| ---: | --- | ---: | ---: | --- |
| 1200 | ns_heavy | 91.7% | 91.7% | 1111 |
| 1200 | ew_heavy | 100.0% | 100.0% | 0011 |
| 2400 | ns_heavy | 89.4% | 100.0% | 2211 |
| 2400 | ew_heavy | 49.4% | 100.0% | 1122 |
| 3600 | ns_heavy | 100.0% | 100.0% | 3322 |
| 3600 | ew_heavy | 99.1% | 100.0% | 2233 |

Legacy (1.5, 2.2) mapped every medium/high matched-plan cycle after the first 15 minutes to 2222 and retained zero directional signs in those groups. The revised encoding retains distinct medium-demand 2211/1122 and high-demand 3322/2233 patterns.

Across all timing plans (including congested runs), the revised diagnostic is 92.1% at low demand, 99.7% at medium and 81.9% at high. High-demand queues can still saturate all categories during severe congestion; this encoding does not represent queue growth, previous timing plan or insertion backlog.

## Tradeoffs and limits

The four-category design does not preserve every low-demand distinction that the old bins represented. The five-category alternative (1.5, 2.2, 3.5, 5.5) retains more low-demand directional detail (98.4% across plans), but expands the table from 256 to 625 states. Retain this alternative for a training-pilot comparison if low-demand performance regresses. Memory is small for either table; the practical tradeoff is how much experience each visited state receives.

These thresholds were selected on development traces, so the reported percentages are calibration diagnostics, not held-out generalization or proof of better traffic control. Fixed timing does not cover switching policies. Planned arrivals are deterministic; seeds change driving behavior. Low-demand evidence uses only one seed. Balanced traffic can reasonably have equal categories, and its smaller fluctuations are not all retained.

## Implementation required before training

- Set the selected thresholds only when introducing the new encoding. Derive category count from the number of boundaries instead of hardcoding three.
- Use four categories per approach and 4^4 = 256 states, three actions, and row index 64*N + 16*S + 4*E + W. The environment already supports counting an arbitrary number of threshold crossings, but the agent, viewer and compatibility checks still assume three categories.
- Initialize a separate zero-filled 256x3 table. Preserve legacy 81x3 checkpoints and their settings; do not resume them under new state meanings.
- Run a short fresh-training pilot on the intended demand mix, monitor visitation and congestion, then select settings with separate validation cases before a full run. Final evaluation inputs remain outside calibration.

No production state encoding or training configuration has been changed by this calibration.

## Verification and artifacts

All 27 runs passed cycle-time, queue aggregation, demand accounting and independent archived trip-count reconciliation. Boundary tests verify that queues exactly 1.5, 3.5 and 5.5 enter categories 1, 2 and 3. All protected input hashes match. SUMO produced 0 emergency-braking warnings and 0 collision messages in the new runs.

- `recommended_state_definition.json`: concrete proposed encoding and Q-table specification.
- `threshold_comparison.csv`: all encoding candidates by demand, pattern, window and plan scope.
- `threshold_states.csv`: cycle-by-cycle re-encoded observations.
- `aggregate_diagnostics.csv`: diagnostics over all timing plans per demand; source group sizes differ, as recorded in metadata.
- `runs.csv`, `cycles.csv`, `routes/`, `logs/`: new medium-demand observations and compressed raw trip records.
- `protocol.json`, `threshold_analysis.json`: protocol, versions, input hashes and analysis definitions.
- `encoding_summary.csv`, `encoded_cycles.csv`, `analysis.json`: preserved first comparison of the original two proposals.

Reproduce collection in a fresh directory with `python calibrate_thresholds.py --output-dir results/threshold_calibration_repeat`. The analysis script reads the default completed calibration directory and refuses to overwrite its existing analysis outputs.

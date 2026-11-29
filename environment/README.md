# Environment

`SUMOEnvironment` runs one complete 100-second signal cycle per action.
`reset(route_file, seed)` returns the initial state;
`step(action)` returns `(next_state, reward, done, info)`.

## State: average queues over the preceding cycle

The state is a tuple in **(north, south, east, west)** order. Each category
summarizes that approach's average stopped vehicles over the preceding
completed cycle, using all 100 one-second samples:

`average_queues[i] = sum(sample[i] for sample in queue_samples) / 100`

| Average stopped vehicles | Category | Value |
| --- | --- | --- |
| Below 1.5 | Low | 0 |
| At least 1.5, below 2.2 | Medium | 1 |
| At least 2.2 | High | 2 |

For example, averages `(1.0, 1.8, 2.6, 2.4)` produce `(0, 1, 2, 2)`.
Averages are fractional counts over time; do not round them before encoding.
There are `3**4 = 81` possible tuples. For a future 81-row Q-table, use
`27*north + 9*south + 3*east + west`.

This replaces the original end-of-cycle snapshot definition. East/west queues
can now affect the state even if their final green clears them before the
cycle ends. The state is historical and partial: it can hide queues that
formed recently, and it depends on the preceding action as well as demand.
It does not guarantee a fully Markov representation of traffic.

Incoming lanes use a hardcoded mapping verified against the fixed network:
north uses `E2_0` through `E2_3`, south uses `-E3_0` through `-E3_3`, east
uses `-E1_0` through `-E1_2`, and west uses `E0_0` through `E0_2`.
Directions describe where traffic comes FROM. Update `approach_lanes` if the
network changes. Each approach sums the lane halting counts (vehicles below
0.1 m/s); outgoing and internal lanes are excluded.

## Reward and transitions

The reward is unchanged: the negative average total stopped-vehicle count
across the completed cycle, including yellow and all-red:

`reward = -sum(total_queue_at_each_second) / 100`

Equivalently, `reward = -sum(average_queues)`, apart from floating-point
roundoff. Next state categorizes these four averages, not the final queues.
`reset()` returns `(0, 0, 0, 0)` because no prior cycle exists and the network
starts empty. No warm-up cycle is silently added.

Every decision occurs at phase zero after the final all-red clearance.
Current phase is omitted because all decisions share this boundary.
Use the state available BEFORE selecting the action in the transition:

```python
state = env.reset(route_file, seed=42)
done = False
while not done:
    action = agent.choose_action(state)  # Agent implementation comes later.
    next_state, reward, done, info = env.step(action)
    agent.update(state, action, reward, next_state, done)
    state = next_state
```

`info['state']` preserves the pre-action state. `info['average_queues']` holds
the completed cycle's four averages; `info['queues']` retains the final raw
counts for diagnostics. `info['queue_samples']` holds the 100 raw samples.
Episodes contain 36 complete cycles (3,600 seconds). Any future Q-table must
be trained with this state definition and thresholds consistently.

## Validation

From the project root, with SUMO and requirements installed:

```sh
python validate_state.py
python validate_state.py --actions 0 --scenarios ew_heavy
python validate_state.py --seeds 42 43 44
```

By default the script runs all three scenarios against all three actions,
with each action held fixed for an entire episode, using seed 42. It does
not train an agent. `summary.json` and `cycles.csv` are written under
`results/state_validation/`. JSON results are grouped by scenario and action.
The CSV includes the previous averages, current averages, and each transition.
Distributions and category frequencies use cycle averages; state counts also
include the initial empty observation. Average minima/maxima retain decimals.

A category occupying at least 80% of one case gets a review flag, not an
automatic failure. A single fixed plan may legitimately maintain similar
queues. Compare combined distributions as well as individual cases.
Seeds vary driving randomness; these scheduled route flows do not acquire
random arrival schedules just because their seed changes.

## Validation findings: (1.5, 2.2), seed 42

All nine episodes passed checks for 100 samples per cycle, per-approach
averages, unchanged reward, next-state encoding, and pre-action state timing.
There were 324 cycles (32,400 simulated seconds), with 26 distinct pre-action
states across the combined runs.

| Scenario | Action 0 states | Action 1 states | Action 2 states |
| --- | --- | --- | --- |
| balanced | 15 | 11 | 11 |
| ns_heavy | 6 | 12 | 3 |
| ew_heavy | 7 | 2 | 9 |

For action 0, N/S-heavy most often produced `(2, 2, 0, 0)` (21 decisions),
and E/W-heavy most often produced `(0, 0, 2, 2)` (18 decisions). Previously,
the snapshot state with thresholds `(3, 6)` exposed only 3, 4, and 2 states
respectively and east/west queues were always low at decision boundaries.
Action-0 average total queues remain 7.096, 6.968, and 7.370 respectively;
changing the state does not change the fixed-time traffic or reward.

Combined category occupancy for each approach is about 39-43% low, 27-32%
medium, and 29-32% high. These results support keeping `(1.5, 2.2)` for the
next experiments. They do not establish optimal thresholds or coverage under
switching policies. Validate additional seeds before final training, then
freeze the state definition and thresholds for training and evaluation.

Earlier snapshot results are preserved in `results/state_validation/end_queue_3_6/`
and `results/state_validation/thresholds_5_10/`. Those files use the older
state definition and report schema, and should not be combined with the new
state counts.

## Fixed-time baseline checks (Step 6)

Run the reproducible checks and full baseline with:

```sh
python check_baseline.py
python check_baseline.py --gui --scenarios balanced
python validate_state.py --actions 0 --output-dir results/fixed_time_baseline
```

The checker compares the loaded signal schedule with the preserved network
in `backups/intersection_fixed_trafficLigh.net.xml`. It checks the signal
state for every executed second of a cycle, including the protected-left,
normal, yellow, and all-red phases. It independently counts vehicles below
0.1 m/s across incoming lanes and compares all 100 samples with reported queues.
It reuses the same environment object, resets after two cycles, checks an
empty network and cleared counters, and reproduces the first cycle exactly.

With `--gui`, the checker holds at 100 seconds for inspection: stopped vehicles
are red and moving vehicles cyan. Compare incoming-lane red vehicles with the
printed final queue counts, then press Enter in the terminal. Diagnostic colors
do not change traffic behavior. SUMO-GUI exits automatically on reset/close.

Seed-42 checks passed for all three scenarios. A balanced GUI inspection
counted `(5, 5, 1, 0)` stopped vehicles in N/S/E/W order, agreeing with the
program at the held observation. Full results and verification records are
saved in `results/fixed_time_baseline/`; see that directory's README.

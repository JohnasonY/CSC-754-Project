# Fixed-time baseline verification

All runs use seed 42 and action 0 at every decision. Each full scenario lasts
3,600 simulated seconds (36 cycles). Queue state uses preceding-cycle averages
and thresholds (1.5, 2.2); the baseline action does not depend on that state.

| Scenario | Average total stopped vehicles | Departed | Arrived | Remaining | Pending |
| --- | --- | --- | --- | --- | --- |
| balanced | 7.096 | 1200 | 1190 | 10 | 0 |
| ns_heavy | 6.968 | 1200 | 1184 | 16 | 0 |
| ew_heavy | 7.370 | 1200 | 1191 | 9 | 0 |

Remaining vehicles are those still in the network at the 3,600-second cutoff;
the run does not drain the network afterward. Vehicle conservation passed:
departed = arrived + remaining in all three cases.

## Verification completed

- Compared the loaded schedule with the preserved original network schedule.
- Verified greens of 10/30/10/30 seconds, four 3-second yellows, and four
  2-second all-red clearances: 100 seconds total.
- Checked actual signal states on all 100 seconds of the first action-0 cycle
  in each scenario, including restoration of phase zero at the boundary.
- Independently counted incoming-lane vehicles with speeds below 0.1 m/s;
  all 100 samples matched lane halting totals in each scenario.
- Reused each environment object and reset after two cycles. Time, counters,
  initial state, and queues cleared; the first cycle reproduced exactly.
- Visually inspected the balanced scenario in SUMO-GUI at the held API time
  of 100 seconds. Red stopped vehicles were counted as north 5, south 5,
  east 1, west 0, matching reported counts. Moving vehicles were colored cyan.
- Checked all 108 full baseline cycles for reward and state-transition consistency.
- Verified GUI reset/close completes automatically with --quit-on-end.

## Files

- `summary.json`: scenario queue distributions and vehicle outcomes.
- `cycles.csv`: all 108 action-0 learning transitions and cycle-average queues.
- `checks.json`: schedule, independent queue-count, and reset checks for all scenarios.
- `gui_checks.json`: balanced GUI-run schedule and reset checks. Visual counts
  above were inspected separately; this file does not automatically verify vision.

These checks establish baseline correctness for the tested scenarios and seed;
they do not assess a trained controller.

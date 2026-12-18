# Earlier fixed-time checks

These checks test the original fixed-time program, not the final learned controller.
Each scenario uses seed 42, action 0, an empty initial network, and 36 complete 100-second cycles.

| Pattern | Mean total queue | Completed trips |
| --- | ---: | ---: |
| Balanced | 7.096 | 1190 |
| NS-heavy | 6.968 | 1184 |
| EW-heavy | 7.370 | 1191 |

All three cases schedule 1200 vehicles.
The remaining vehicles are still in the network at the one-hour cutoff; none are waiting to enter.

The checker verifies the preserved signal schedule, incoming stopped-vehicle counts,
cycle transitions, vehicle accounting, and reset behavior.
Each cycle has 10/30/10/30 green seconds, four 3-second yellows, and four 2-second all-red intervals.

See [checks.json](checks.json), [summary.json](summary.json), [cycles.csv](cycles.csv),
and [gui_checks.json](gui_checks.json).
Run check_baseline.py from the project root to repeat base-environment checks.

These three development runs are not the 45-case final baseline.
The final paired results are described in the [main README](../../README.md).

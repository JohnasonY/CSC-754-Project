# Simulation environment

[environment.py](environment.py) advances one complete 100-second cycle per action.
reset(route_file, seed) starts an empty network; step(action) returns the next state, reward, end flag, and measurements.
There are 36 cycles in a one-hour episode.

Queues sum stopped vehicles below 0.1 m/s on the incoming lanes.
The environment samples them every second and averages all 100 samples per cycle.
Outgoing and internal lanes are excluded.
Directions describe where vehicles come from: north E2, south -E3, east -E1, and west E0.

The base environment uses four queue categories with cutoffs 1.5 and 2.2, giving 81 states.
Its reward is negative cycle-average total queue.
It is the historical implementation, not the final state definition.

The [final environment](../experiments/state_fine_actions/state.py) adds total-queue categories,
NS/EW imbalance, previous-plan history, and a three-cycle observed-entry window.
Training scales the queue penalty using training-only fixed-time references.
The final experiment disables automatic jam teleport recovery.

Waiting time is cumulative stopped seconds per vehicle that entered, including unfinished trips.
It excludes insertion delay and vehicles unable to enter.
Throughput counts trips completed before the one-hour cutoff.
Unfinished demand includes vehicles still traveling and those waiting to enter.

The final case runner collects waiting metrics from SUMO trip records.
See the [final experiment](../experiments/state_fine_actions/README.md) for a working validation example.
For base-model checks, use validate_state.py and check_baseline.py from the project root.

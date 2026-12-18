Earlier 400-episode demand evaluation

This folder compares the legacy 81-state, three-action controller with fixed-time control.
It uses 15 matched cases per controller at each of 1200, 2400, and 4800 vehicles/hour.
All simulations last one hour and start empty.

demand_comparison.csv contains demand-level means.
case_results.csv contains all 90 individual controller runs.
protocol.json records inputs, warnings, hashes, and aggregation rules.
The longest wait is the largest across cases, not an average of case maxima.

Waiting times include departed unfinished vehicles, but exclude insertion delay and uninserted vehicles.
At 4800 vehicles/hour, automatic jam teleport recovery occurred and is included in the results.
The final report instead uses 3600 as high demand, with recovery disabled.

This older evaluation has already been run.
It is not the final report's unused 18-case test set, and its metrics must not be mixed with the final 45-case comparison.
See ../../README.md and ../../experiments/state_fine_actions/README.md for the final controller.

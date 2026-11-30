# Traffic demand files

The original training demand files are:

- `balanced.rou.xml`: similar demand from all four approaches.
- `ns_heavy.rou.xml`: more north/south demand.
- `ew_heavy.rou.xml`: more east/west demand.

Keep total demand and simulation duration comparable across scenarios.
Each contains routes and numbered deterministic flows for the configured
3600-second episode.

`validation/` and `evaluation/` contain independent NETEDIT-editable demand
variants authored by `prepare_evaluation_cases.py`, five per scenario in each
split. Open the matching native NETEDIT project under `simulations/<split>/`.
Validation may inform tuning; reserve the evaluation split for the fixed final
model. All cases are listed in `simulations/evaluation_cases.json`.

Reuse the same demand file for both controllers within each paired comparison,
and record the SUMO seed for each run. A seed
in a filename does not configure SUMO. Deterministic flows do not acquire
random arrival times just because the seed changes. For evaluation on new
traffic schedules, add distinct demand files or intentionally randomized
flows and keep evaluation cases separate from training.

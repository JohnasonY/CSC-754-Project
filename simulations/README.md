# Independent comparison cases

`evaluation_cases.json` is the authoritative list of case IDs, splits,
scenario labels, SUMO seeds, demand hashes, directional vehicle counts, and
file paths. Each split contains five variants per scenario (15 cases).

- `validation/`: run these to compare model versions or training settings.
- `evaluation/`: reserve these until the final model and settings are fixed.
- The three top-level SUMO configurations load the original training demands.

Each new case has a native `.netecfg` NETEDIT project and a `.sumocfg` SUMO
configuration. For example, from the repository root in PowerShell:

```powershell
& "$env:SUMO_HOME\bin\netedit.exe" -c simulations/validation/balanced_01.netecfg
```

This opens the existing network and the matching `.rou.xml` demand. Switch to
demand mode to inspect the 12 flows (four approaches, three movements each).
Flow counts describe vehicles over the whole 3600-second interval, not vehicles
per second. Editing/saving a demand changes its hash; update the manifest's hash
and expected counts deliberately before rerunning comparisons. If a final case
is used for tuning, it is no longer a held-out final assessment case.

All variants keep the same network, vehicle type, 1200 total vehicles, duration,
and 70/15/15 movement proportions. Only directional allocations vary. Example:

| Case | North | South | East | West | Seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| validation_balanced_01 | 280 | 320 | 300 | 300 | 2000 |
| validation_ns_heavy_01 | 400 | 400 | 200 | 200 | 2005 |
| validation_ew_heavy_01 | 200 | 200 | 400 | 400 | 2010 |

These numbered deterministic flows yield different planned departures from
training; they do not change demand partway through an episode. The seeds in
`.sumocfg` files and the seeds explicitly passed by `evaluate.py` agree. A file
name alone does not set a seed.

`prepare_evaluation_cases.py` authors these native XML inputs reproducibly and
refuses to overwrite them. NETEDIT was used in configuration-save mode to
parse/export all 30 `.netecfg` projects. SUMO parsed all 30 `.sumocfg` inputs
with XML validation and a zero-length horizon; no final evaluation traffic
was simulated by these structural checks. Actual controller comparisons use
the shared Python environment for both controllers. Opening `.sumocfg` alone
runs the network's original automatic signal program, not the Q-learning policy.

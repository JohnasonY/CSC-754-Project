# Simulation inputs

The [main README](../README.md) summarizes the final report.
Use the [final manifest](../experiments/state_fine_actions/data/manifest.json) for its traffic cases.

| Dataset | Purpose and status |
| --- | --- |
| experiments/state_fine_actions/data/training | 45 cases used for final training and row refinement |
| experiments/state_fine_actions/data/validation | 45 matched cases used for selection and replay |
| experiments/state_fine_actions/data/test | 18 reserved cases, not performance-tested |
| simulations/multidemand_v2 | Earlier mixed-demand experiment with 18 validation cases |
| evaluation_cases.json and validation/evaluation here | Legacy 1200-vehicle/hour protocol |
| evaluation_scaled | Legacy 2400/4800 demand evaluation |

The legacy evaluation split was used in the completed 400-episode evaluation.
It is not the unused final test set for the current report.

Final traffic covers three demand levels and three directional patterns.
Road shares vary slightly around their targets; arrivals vary across six 600-second periods.
All final runs start empty, last one hour, and disable jam teleport recovery.

Native .sumocfg files open in SUMO-GUI with fixed-time control.
The Python controller must be used to run the learned policy.
Manifests record IDs, routes, seeds, and hashes so both controllers receive matching inputs.
See the [final experiment guide](../experiments/state_fine_actions/README.md) for a frozen comparison.

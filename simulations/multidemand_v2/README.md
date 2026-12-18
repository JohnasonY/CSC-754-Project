# Earlier mixed-demand inputs

These files support the earlier 256-state experiment, not the final seven-plan evaluation.

| Split | Cases | Use |
| --- | ---: | --- |
| Training | 45 | Five variants per demand/pattern group |
| Validation | 18 | Two matched cases per group |
| Test | 18 | Reserved during selection |

Demand is 1200, 2400, or 3600 vehicles/hour, with balanced, NS-heavy, or EW-heavy patterns.
Variants change road shares slightly and distribute arrivals across six 600-second periods.
Hourly totals stay exact. SUMO seeds change driving behavior, not the planned schedule.

All simulations start empty, last one hour, and disable jam teleport recovery.
Native .sumocfg files run fixed-time control when opened directly.
The Python experiment applies the learned plan.

See [the saved results](../../results/multidemand_v2/README.md).
The final report uses the separate [45-case validation dataset](../../experiments/state_fine_actions/data/manifest.json).

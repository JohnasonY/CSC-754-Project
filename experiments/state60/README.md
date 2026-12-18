# Earlier 60-state experiment

This development step replaced four separate queue categories with total queue, NS/EW imbalance, and previous timing plan.
It has 4 × 5 × 3 = 60 states and three actions.
The [final report](../../README.md) later adds arrivals and seven timing plans.

Total-queue cutoffs are 10/18/30 vehicles.
Queue imbalance is (NS - EW) / total, or zero when empty.
Its categories use boundaries -0.3, -0.1, +0.1, and +0.3.
The empty reset state is (0, 2, 0).
See [state_definition.json](state_definition.json) for calibration and exact boundary rules.

This controlled comparison kept the earlier 256-state model's traffic, seeds, reward, and learning settings.
It completed 360 episodes, using 45 training cases and 18 validation cases; episode 360 was selected.
On those 18 cases, mean queue was 24.321 for fixed-time, 26.802 for the 256-state model, and 15.885 for this model.

See [results/validation](results/validation) for the case and group comparisons
and [results/settings.json](results/settings.json) for the selected checkpoint.
Group waiting-time maxima are the largest across cases, not averages of maxima.
The 18 reserved tests were not used for performance selection.

This is historical evidence on a different validation set.
Do not directly compare its overall average with the final report's 45-case average.

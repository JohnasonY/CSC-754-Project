# Earlier arrival-aware controller

This step adds recent arrival volume and NS/EW arrival imbalance to the 60-state model.
The resulting table has 4 × 5 × 3 × 3 × 3 = 540 states and three actions.

Arrivals count actual entries over the previous three completed cycles.
Volume cutoffs are 1800/3000 vehicles/hour; imbalance has a neutral band of +/-0.15.
Queue cutoffs remain 10/18/30 and imbalance boundaries remain +/-0.1 and +/-0.3.
The policy receives no future demand or scenario labels.
Blocked vehicles are not counted until they enter.

The fresh 1800-episode run did not pass the protection rule.
A separate [360-episode transfer trial](../state_arrivals_transfer/README.md), followed by training-only row refinement,
produced a qualified controller at proposal 11.
Its five improved traffic groups are the baseline for the later seven-plan experiment.

The consolidated result is [results/review/selection.json](results/review/selection.json),
not the rejected fresh trial's settings alone.
The saved model is [results/qualified_controller.npy](results/qualified_controller.npy);
use the Agent and Environment in [state.py](state.py).

[controller_review.csv](results/review/controller_review.csv) contains nine group summaries,
and [case_metrics.csv](results/review/case_metrics.csv) contains 45 matched cases.
Training and validation each have 45 cases; 18 test cases remain reserved.
These are selection-set validation results.

This is the previous 540 × 3 controller, not the final report's 1260 × 7 model.
See the [final experiment](../state_fine_actions/README.md).

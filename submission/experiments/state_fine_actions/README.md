# Final seven-plan controller

This is the final experiment in the [simplified report](../../README.md).
It uses one 1260 × 7 Q-table for all nine traffic groups, with no scenario-label routing.
The selected policy is [results/qualified_controller.npy](results/qualified_controller.npy).

## Model and training

The state combines total queue, NS/EW queue imbalance, previous plan, recent arrival volume, and arrival imbalance.
Queue cutoffs are 10/18/30; queue-imbalance boundaries are +/-0.1 and +/-0.3.
Arrivals use the last three completed cycles, with volume cutoffs 1800/3000 and a neutral imbalance band of +/-0.15.
The [state definition](state_definition.json) records exact boundaries and initialization.

NS/EW normal greens are 30/30, 40/20, 20/40, 32/28, 28/32, 35/25, and 25/35 seconds.
Every cycle remains 100 seconds, including protected-left greens and clearance stages.
See [timing_choices.csv](timing_choices.csv).

Training uses 900 episodes, gamma 0.95, epsilon 0.15 decaying by 0.997 to 0.03,
and alpha = max(0.002, 0.01 / sqrt(1 + visits / 50)).
It expands the qualified 540 × 3 arrival-aware controller while preserving initial greedy choices.
The reward divides negative cycle-average queue by a training-only fixed-time reference.

No raw training checkpoint passed the full gate.
Refinement starts from the expanded previous controller and tests up to 30 row changes learned by episode 900.
It keeps a row only if no training group mean queue rises and at least one falls.
Frozen candidates must also avoid regression against the previous controller in all nine validation groups,
with a strict improvement in at least one of the four remaining target groups.
The final policy is **refinement proposal 4**.

## Results and limits

All 45 matched validation cases were independently replayed.
Average queue fell 40.75%, average waiting time fell 54.71%, and completed trips rose 5.56%.
See the [main results table](../../README.md#average-validation-results) for all eight metrics.

Five groups improved in mean queue; four still exceeded fixed-time control.
High EW-heavy demand had the strongest gain and a large effect on the averages.
The largest individual wait increased in eight groups.
The 32/28 plan was used 193 times; the other new plans were unused.
These are selection-set validation results. The 18 reserved test cases remain unused.

## Read the evidence

- [review/case_metrics.csv](results/review/case_metrics.csv): all 45 paired cases.
- [review/controller_review.csv](results/review/controller_review.csv): nine group summaries.
- [review/selection.json](results/review/selection.json): final selection.
- [final_audit.json](results/final_audit.json): saved-policy replay checks.
- [data/manifest.json](data/manifest.json): 45 training, 45 validation, and 18 test cases.
- [refinement/protocol.json](results/refinement/protocol.json): training-only row update rules.

Case means have equal weight in the report's overall table.
Waiting times include departed unfinished vehicles but exclude insertion delay.
Group maximum wait is the largest across five cases; the overall summary averages the 45 case maxima.

## Run one frozen validation case

After the setup in the main README, run this Python code from the project root:

```python
import json
from pathlib import Path
from experiments.state_fine_actions.validation import run_validation

folder = Path("experiments/state_fine_actions")
manifest = json.loads((folder / "data/manifest.json").read_text())
case = next(c for c in manifest["cases"] if c["split"] == "validation")
table = folder / "results/qualified_controller.npy"

print(run_validation((case, table, "q_learning")))
print(run_validation((case, table, "fixed_time")))
```

This runs two one-hour simulations with matched inputs, without learning or changing saved results.
Opening a native .sumocfg alone runs fixed-time control, not this policy.

The training, refinement, and review entry points are training.py, refine.py, and review.py.
They use protected output folders; an existing completed experiment cannot be rerun in place.

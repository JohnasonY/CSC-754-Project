# CSC 754 Developed Model Submission

Author: Jiaxing Rong

Project: Reinforcement Learning in Traffic Signal Control

Repository: https://github.com/JohnasonY/CSC-754-Project

Report: https://docs.google.com/document/d/1fuK0mr7kL9cy_B_B6s4w-lKPZlHzTAA1I1QM6Hqcymw/edit

## Start here

The final trained model is `experiments/state_fine_actions/results/qualified_controller.npy`.
It is one 1260 by 7 Q-table, selected as refinement proposal 4.
Its metadata is in the adjacent `qualified_controller.json`.
The exact state encoding and seven signal timing plans are recorded in
`experiments/state_fine_actions/state_definition.json` and `timing_choices.csv`.

Use the final experiment's Agent and Environment to load this policy.
Root-level `demo.py` and `evaluate.py`, and the `Q-tables/` directory,
belong to earlier models. They are retained as development history and dependencies.

## Install and run

Use Python with the dependencies in `requirements.txt`. The original project environment
used Python 3.14.1. Install SUMO 1.28.0 and expose its tools through PATH or SUMO_HOME
when using the standalone SUMO runners. The final runner uses libsumo 1.28.0.

From this submission folder, on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_final_model.py
```

The script runs the first validation case twice: once with the saved Q-learning
policy and once with fixed-time control, using the same route and seed.
It prints queue, waiting-time, and throughput metrics. Learning and exploration
are disabled, and the saved policy and evidence are preserved.
No retraining is needed. Opening a `.sumocfg` directly runs fixed-time control.

## Included contents

- `README.md`: project overview, methodology, aggregate results, and limitations.
- Python source, `agents/`, `environment/`, and `experiments/`: model implementation,
  training, selection, evaluation, and required earlier experiment dependencies.
- `models/`, `simulations/`, and experiment `data/` folders: SUMO network, routes,
  configurations, manifests, and training/validation/reserved-test inputs.
- Final experiment `results/`: saved policy, checkpoints, training records,
  refinement records, and audit evidence.
- `results/`: threshold calibration and high-demand screening used in the report,
  plus small predecessor model dependencies. See `results/README.md` for the mapping.
- `tests/`: existing verification tests.
- `SUBMISSION_FILES.csv`: relative paths, byte sizes, and SHA-256 hashes of packaged
  files, excluding the inventory itself and `SUBMISSION_CHECK.txt`.
- `SUBMISSION_CHECK.txt`: checks performed on this packaged copy.

The original folder structure is preserved because imports and SUMO configurations
use it. Version-control files, virtual environments, Python caches, temporary build
files, backups, and raw `.log`, `.gz`, and root-results XML outputs are excluded.
Historical results unrelated to the report are omitted. Earlier experiment READMEs
may refer to omitted results; use the final frozen-policy runner above.
Archived metadata may contain original machine paths; runtime inputs are resolved
from this submission folder by `config.py`.

## Final results and evidence

See `experiments/state_fine_actions/results/`:

- `review/case_metrics.csv`: 45 matched validation comparisons.
- `review/controller_review.csv`: nine traffic-group summaries.
- `review/selection.json`: final selection decision.
- `final_audit.json`: original saved-policy replay audit.
- `refinement/protocol.json`: refinement procedure and decisions.

The reported mean queue reduction is 40.75%, mean waiting-time reduction is 54.71%,
and completed trips increase by 5.56%. These are validation results used during
selection; improvements do not hold for every traffic group.
The 18 reserved test cases remain unused.

Submit the final report PDF separately if required by the course instructions.

# CSC-754: Adaptive Traffic Signal Timing

SUMO simulation of one intersection with a shared tabular Q-learning agent.
The cycle-based environment, fixed-time checks, and Q-learning agent are
implemented. Step 8 trains and saves the agent; Step 9 supports frozen paired
comparisons on independent validation and reserved final evaluation demands.

## Setup

Install SUMO separately. Make `sumo` available on PATH, or set `SUMO_HOME`
to the SUMO installation directory. Install Python dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The local `.venv` created during development uses the existing Python 3.14.1
installation's NumPy, TraCI, and sumolib via system site packages. A normal
isolated environment installed with the commands above also works.

## Training (Step 8)

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe plot_training.py
```

Training defaults to 200 headless episodes of 3,600 simulated seconds each
(36 complete 100-second decisions). Each shuffled block contains all three
training scenarios: `balanced`, `ns_heavy`, and `ew_heavy`. The agent is created
once, and the same 81-by-3 Q-table is updated across every scenario. Each episode
starts with an empty network at time zero and phase zero. Yellow and all-red
phases are retained.

Agent exploration uses seed 42. SUMO is explicitly passed seeds 1000 through
1199 for the initial run. Epsilon stays constant within an episode and is
multiplied by 0.99 after its final update, with a floor of 0.05. After 200
episodes it is approximately 0.134. Greedy ties favor the lowest action index.

Outputs:

- `results/training.csv`: episode, scenario, SUMO seed, total reward, average
  queue, epsilon used before decay, completed trips, decisions, elapsed seconds,
  departed vehicles, vehicles still in the network, pending vehicles, and counts
  for actions 0/1/2 (balanced, N/S priority, E/W priority).
- `Q-tables/q_table.npy`: Q-values, saved after each completed episode.
- `results/training_settings.json`: settings, input paths and SHA-256 hashes,
  complete episode schedule, software versions, completion status, final epsilon,
  and final table hash.
- `results/training_plots/learning_curves.png`: raw and smoothed reward/queue
  curves by scenario, exploration, and action shares over time.
- `results/training_plots/action_frequencies.png`: action shares by scenario.
- `results/training_plots/summary.json`: first/last same-scenario window means
  and action counts. These are descriptive training diagnostics.

Episode reward is the sum of negative cycle-average total incoming queues.
Episode average queue is total incoming queue vehicle-seconds divided by elapsed
simulation seconds; completed trips count arrivals before the episode ends.
For the fixed 36-cycle duration, reward equals -36 times average queue.

The CSV is flushed and the table/settings are saved after each completed
episode. Failed runs are marked in the settings. New checkpoints save exploration
RNG state and epsilon in the settings, and table/settings replacement is atomic
per file. A normal invocation starts fresh; resume is explicit. The script
refuses to replace existing outputs unless `--overwrite` is supplied, and resume
always requires separate outputs to preserve its parent experiment.
For a separate short smoke run:

```powershell
.\.venv\Scripts\python.exe train.py --episodes 3 --output-dir results/smoke --q-table results/smoke/q_table.npy
.\.venv\Scripts\python.exe plot_training.py --csv results/smoke/training.csv --output-dir results/smoke/plots
```

`--seed`, `--sumo-seed-start`, and `--episodes` control reproducible fresh runs.
Use separate output paths for additional experiments. `--overwrite` replaces
previous training outputs; rerun the plot command afterward.

### Continue the 200-episode model to 400 total episodes

```powershell
.\.venv\Scripts\python.exe train.py --episodes 400 --resume-table Q-tables/q_table_200_episodes.npy --resume-settings results/training_200_settings.json --resume-csv results/training.csv --resume-rng-seed 43 --output-dir results/training_400 --q-table Q-tables/q_table_400_episodes.npy
.\.venv\Scripts\python.exe plot_training.py --csv results/training_400/training.csv --output-dir results/training_400/plots
.\.venv\Scripts\python.exe evaluate.py --split validation --q-table Q-tables/q_table_400_episodes.npy --training-settings results/training_400/training_settings.json --output-dir results/validation_400
.\.venv\Scripts\python.exe plot_evaluation.py --results-dir results/validation_400
.\.venv\Scripts\python.exe compare_checkpoints.py
```

`--episodes 400` means a total target of 400, so this runs only episodes
201-400. The original table, epsilon (approximately 0.134), inputs, learning
settings, and scenario schedule are checked/restored. SUMO seeds are 1200-1399;
validation and final evaluation seeds are rejected by the training script.
At 400 episodes epsilon is at the 0.05 floor.

The legacy 200-episode experiment did not save exploration RNG state. Its
continuation uses an explicitly recorded new exploration seed (43), so this
is Q-table/epsilon continuation, not an exact replay of a single uninterrupted
400-episode run. New checkpoints include RNG state for exact future continuation
at an episode boundary when the simulation/software environment is unchanged.
Resume rejects changed input hashes/settings or inconsistent CSV/checkpoint
history before launching SUMO.

The new CSV contains all 400 episodes, with original measurements from the
first 200 copied and the new 200 appended. It additionally records
`expected_vehicles`, `not_departed`, and `unfinished_demand`; these columns
are derived for the original rows from their original demand and trip counts.
Original CSV/model/settings files are preserved. The saved settings identify
the parent experiment and whether exploration RNG was restored or reseeded.

Compare both frozen versions using the same validation cases. Choose a model
based on those results; final evaluation cases remain reserved.
`compare_checkpoints.py` writes `results/comparison_200_400/paired.csv`,
`summary.json`, and `comparison.png`. It checks matched cases, environment,
metric definitions, software version, and baseline results before comparing.

The continuation to 400 episodes completed (14,400 total decisions). The same
15 validation cases were rerun with frozen control; baseline results matched
the original comparison. Mean total incoming queue:

| Scenario | Fixed-time baseline | 200 episodes | 400 episodes |
| --- | ---: | ---: | ---: |
| balanced | 6.846 | 6.939 | 6.866 |
| ns_heavy | 7.063 | 6.744 | 6.642 |
| ew_heavy | 7.279 | 7.186 | 6.848 |

The 400-episode model reduced scenario mean queue versus the 200-episode model
in all three scenarios, but not in every paired case. Completed trips changed
from 1189.6 to 1189.0 (balanced), 1185.8 to 1186.2 (ns_heavy), and 1191.4 to
1191.8 (ew_heavy). Balanced still has slightly higher mean queue and fewer
completed trips than fixed-time baseline. These validation results support
further analysis; final evaluation traffic remains unrun.

### Continue the 400-episode model to 600 total episodes

```powershell
.\.venv\Scripts\python.exe train.py --episodes 600 --resume-table Q-tables/q_table_400_episodes.npy --resume-settings results/training_400/training_settings.json --resume-csv results/training_400/training.csv --output-dir results/training_600 --q-table Q-tables/q_table_600_episodes.npy
.\.venv\Scripts\python.exe plot_training.py --csv results/training_600/training.csv --output-dir results/training_600/plots
.\.venv\Scripts\python.exe evaluate.py --split validation --q-table Q-tables/q_table_600_episodes.npy --training-settings results/training_600/training_settings.json --output-dir results/validation_600
.\.venv\Scripts\python.exe plot_evaluation.py --results-dir results/validation_600
.\.venv\Scripts\python.exe compare_checkpoints.py --reference-dir results/validation_400 --candidate-dir results/validation_600 --reference-label "400 episodes" --candidate-label "600 episodes" --output-dir results/comparison_400_600
```

This runs only episodes 401-600, using SUMO seeds 1400-1599 and the same
training demands/settings. Epsilon remains at 0.05. The 400-episode checkpoint
includes exploration RNG state, so this continuation restores that state rather
than reseeding. The earlier legacy 200-to-400 reseeding remains part of the
experiment history. All 600 rows are saved in a separate combined CSV; parent
models, settings, and results are preserved. Validation uses the same 15 cases;
final evaluation traffic stays reserved while choosing a model.

The continuation to 600 episodes completed (21,600 total decisions). On the
same 15 validation cases, the 600-episode model had higher mean queue than
the 400-episode model in every scenario:

| Scenario | Fixed-time baseline | 400 episodes | 600 episodes |
| --- | ---: | ---: | ---: |
| balanced | 6.846 | 6.866 | 7.046 |
| ns_heavy | 7.063 | 6.642 | 6.800 |
| ew_heavy | 7.279 | 6.848 | 6.974 |

Each scenario had four cases with higher queue and one with lower queue versus
400 episodes. Mean completed trips changed from 1189.0 to 1189.4 (balanced),
1186.2 to 1185.0 (ns_heavy), and 1191.8 to 1190.0 (ew_heavy). This validation
comparison favors keeping the 400-episode model as the candidate for final
assessment. It does not establish why the extra training worsened results or
prove broad generalization. Preserve both checkpoints and avoid assuming that
more training guarantees improvement. Full results are in
`results/comparison_400_600/` and `results/validation_600/`; final evaluation
traffic remains unrun.

## Evaluation separation (Step 9)

`evaluate.py` loads a read-only saved table, sets epsilon to zero, selects
actions with `training=False`, and never updates or decays the agent. Baseline
always uses action 0. Each matched pair uses the same demand, explicit SUMO seed,
3600-second duration, empty initial network, initial phase, and shared metric
definitions. The in-memory table and its file hash are checked for changes.

The 200-episode model and settings are preserved separately as
`Q-tables/q_table_200_episodes.npy` and `results/training_200_settings.json`.
Future training can write the original output paths without replacing this pair.
To assess another trained model, pass both `--q-table` and `--training-settings`.

The case manifest is `simulations/evaluation_cases.json`. Each scenario has:

| Split | Demand files | SUMO seeds | Use |
| --- | --- | --- | --- |
| validation | 5 per scenario, 15 total | 2000-2014 | Compare training choices |
| evaluation | 5 per scenario, 15 total | 3000-3014 | Reserved final assessment |

All 30 demands contain 1200 vehicles over 0-3600 seconds, with stationary
deterministic flows and 70% straight / 15% left / 15% right movements. Approach
allocations differ from training and from each other. The variants sample
nearby demand conditions; they do not cover all possible traffic conditions.
They were authored as XML by `prepare_evaluation_cases.py`; native `.netecfg`
files were also parsed and exported by NETEDIT. No NETEDIT GUI editing is claimed.
The generator refuses to overwrite existing files. See `simulations/README.md`.

```powershell
.\.venv\Scripts\python.exe evaluate.py --check-only
.\.venv\Scripts\python.exe evaluate.py --split validation
.\.venv\Scripts\python.exe plot_evaluation.py --results-dir results/validation
```

The validation run executes 15 pairs (30 headless simulations). Outputs under
`results/validation/` are `runs.csv`, `paired.csv`, `settings.json`, `summary.json`,
and `paired_comparison.png`. Prior comparison outputs are protected; choose a
new `--output-dir` to run another experiment. Settings include input/model hashes
and an explicit completion status. Queue reduction is positive when trained
control reduces queues; completed trips and unfinished demand are also reported.
`not_departed` includes pending insertion vehicles; these must not be added twice.
The recorded queue metric is a vehicle count, not average vehicle waiting time.

The first 15-pair validation comparison of the 200-episode model completed:

| Scenario | Baseline mean queue | Trained mean queue | Cases with reduced queue |
| --- | ---: | ---: | ---: |
| balanced | 6.846 | 6.939 | 0/5 |
| ns_heavy | 7.063 | 6.744 | 5/5 |
| ew_heavy | 7.279 | 7.186 | 4/5 |

Mean completed trips were 1190.2 vs 1189.6 (balanced), 1184.2 vs 1185.8
(ns_heavy), and 1191.4 vs 1191.4 (ew_heavy), baseline vs trained. The model
is not uniformly better: balanced cases all worsened, and one E/W case
worsened. These are small-sample validation results, not final assessment
or statistical-significance claims. Both model files remained unchanged.

Final evaluation cases are structurally checked but their traffic has not been
run. Once the model and settings are fixed, the final command is:

```powershell
.\.venv\Scripts\python.exe evaluate.py --split evaluation
.\.venv\Scripts\python.exe plot_evaluation.py --results-dir results/evaluation
```

Current flow files specify deterministic arrival schedules with `number`,
`begin`, and `end`. New SUMO seeds may change stochastic driving behavior but
do not create new planned arrival schedules. The supplied demand variants and
reserved seeds address that separation. Validation cases may inform tuning;
final evaluation cases must not. Training plots do not establish an improvement
over baseline, and more training may or may not help.

## Project files

- `config.py`: paths, timing plans, queue thresholds, and training defaults.
- `environment/environment.py`: SUMO reset, cycle stepping, reward and metrics.
- `agents/q_learning.py`: tabular Q-learning, epsilon-greedy actions, save/load.
- `train.py`: shared-table training and experiment logging.
- `plot_training.py`: training diagnostics.
- `evaluate.py`, `plot_evaluation.py`: frozen paired comparisons and plots.
- `prepare_evaluation_cases.py`: reproducible native demand/config authoring.
- `check_baseline.py`, `validate_state.py`: environment checks.
- `models/networks/`, `models/routes/`: network and training demands.
- `simulations/`: SUMO configurations.
- `demo.py`: original GUI demonstration.

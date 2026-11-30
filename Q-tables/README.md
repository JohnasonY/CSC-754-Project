# Q-tables

Stores Q-tables generated during training. The configured output file is
`q_table.npy`, which will be loaded for evaluation.

`train.py` saves this table after each completed training episode. Experiment
settings and completion status are in `results/training_settings.json`.
The table contains 81 states by 3 timing-plan actions and is shared across all
three training scenarios. It stores Q-values only, not a resumable RNG state.
New `train.py` checkpoints store epsilon and exploration RNG state separately
in their matching experiment settings JSON.

`q_table_200_episodes.npy` preserves the first completed 200-episode model.
Its matching settings are `results/training_200_settings.json`. Frozen
comparisons default to this model/settings pair. To view this snapshot:

```powershell
.\.venv\Scripts\python.exe Q-tables/view_q_table.py --table Q-tables/q_table_200_episodes.npy
```

`q_table_400_episodes.npy` is the separate target for continuing that table
through episode 400. Its settings/combined history are under
`results/training_400/`. Check `training_settings.json` for completion status.

```powershell
.\.venv\Scripts\python.exe Q-tables/view_q_table.py --table Q-tables/q_table_400_episodes.npy
```

`q_table_600_episodes.npy` is the separate target for continuing the 400-episode
checkpoint through episode 600. Its settings/combined CSV are under
`results/training_600/`. This continuation restores the saved exploration RNG
and epsilon (0.05). Check its settings for completion status.

```powershell
.\.venv\Scripts\python.exe Q-tables/view_q_table.py --table Q-tables/q_table_600_episodes.npy
```

For evaluation, load the table, use `training=False` for action selection,
and never update Q-values or decay epsilon. Performance on held-out demand
has not been established by the training curves.

## View the table

From the project root:

```powershell
.\.venv\Scripts\python.exe Q-tables/view_q_table.py
```

The script prints all 81 states in north/south/east/west order, the three
Q-values, and the greedy action using the same lowest-index tie rule as the
agent. Categories are 0=low, 1=medium, 2=high. All-zero rows are marked;
zero values may simply be untouched initial values. Q-values estimate future
cumulative reward, not individual cycle queue counts. The script only reads
the table and does not start SUMO.

Use `--table path/to/another.npy` to inspect a different saved table.

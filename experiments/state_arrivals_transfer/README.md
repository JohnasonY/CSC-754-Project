# Conservative arrival-aware transfer trial

This is a second, separate trial of the same single 540-state controller. It is
not a controller bank or a runtime mixture. It uses the exact same traffic and
offline acceptance gate as `experiments/state_arrivals`.

Initialization repeats each incumbent 60x3 Q row across its nine arrival
substates. For every possible observation, the initial greedy action is therefore
identical to the incumbent. This is a Q-value prior, not an uninterrupted resume
or a new claim of improvement. Arrival-specific choices can develop during
fine-tuning. Scenario names are never inputs to action selection.

The trial runs 360 episodes, validates every 90, starts epsilon at 0.1, decays by
0.995 to a 0.02 floor, and uses alpha=max(0.002,0.01/sqrt(1+visits/50)). Gamma,
normalized reward, state boundaries and gate remain unchanged. Seeds are
20261219 for the learner/schedule and 30001-30360 for episodes.

All three protected group mean queues and all other six must be no worse than
the incumbent, with at least one strict improvement among the other six. Only
passing checkpoints receive `results/accepted_q_table.npy`. If there are no
passing checkpoints, the saved `best_candidate_q_table.npy` is diagnostic only.

Folders mirror the fresh trial: data/training, data/validation, data/test,
results/training, results/validation and results/checkpoints. Settings explicitly
record the projection and initial table hash. All validation is frozen and uses
the same 45 cases. The final test set remains outside performance selection.

The two protocols are compared only by the same predeclared acceptance and ranking
rule. At most one qualified table is recommended globally after selection.
No per-scenario controller selection and no graphs are used.

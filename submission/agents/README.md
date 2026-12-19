# Q-learning agents

The project uses Q-tables, not neural networks.
An agent chooses the action with the highest Q-value, with random exploration during training.
The update is Q(s,a) += alpha × (reward + gamma × max Q(next_state) - Q(s,a)).
At the final cycle, the target is reward only.

[q_learning.py](q_learning.py) is the original **81 × 3** implementation.
Its states are four approach queue categories, and its actions are balanced, NS-priority, or EW-priority.
The original defaults are alpha 0.1, gamma 0.95, and epsilon 1.0 decaying by 0.99 to 0.05.

The [final agent](../experiments/state_fine_actions/state.py) extends this base to **1260 × 7**.
It adds arrival information, previous-plan history, finer actions, and a visit-based learning rate.
Its model is [qualified_controller.npy](../experiments/state_fine_actions/results/qualified_controller.npy).

For frozen inference, call select_action(state, training=False) and do not update values.
Greedy ties choose the lowest action index.
Use the matching experiment class for each saved table; the original loader expects 81 × 3.

See the [main README](../README.md) for the final results and limitations.

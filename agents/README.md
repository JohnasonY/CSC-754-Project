# Agents

Contains the Q-learning traffic signal agent.

`q_learning.py` implements `QLearningAgent` using an initially zero NumPy
Q-table of shape `(81, 3)`. No neural network is used.

- States are `(north, south, east, west)` queue categories, each in `0..2`.
  The row is `27*north + 9*south + 3*east + west`.
- Actions are `0` balanced, `1` north-south priority, `2` east-west priority.
- `select_action(state)` uses epsilon-greedy exploration. Pass a `seed` to
  the constructor for reproducible random choices. Greedy ties always choose
  the lowest action index, including action 0 when all values are zero.
- `update(state, action, reward, next_state, done)` uses
  `Q += alpha * (reward + gamma * max(Q[next_state]) - Q)` when nonterminal.
  When `done=True`, the target is only `reward`, including the final cycle
  at the finite episode's time limit.
- Call `decay_epsilon()` exactly once after each completed training episode.
  Epsilon stays constant within the episode and becomes
  `max(epsilon_min, epsilon * epsilon_decay)` afterward. Initial settings
  come from `config.py`: alpha 0.1, gamma 0.95, epsilon 1.0, minimum 0.05,
  decay 0.99.
- `save()` and `load()` default to `Q-tables/q_table.npy`. Loading checks shape
  and finite numeric values. Only Q-values are saved, not epsilon or RNG state.

For evaluation, use `select_action(state, training=False)` and do not call
`update()` or `decay_epsilon()`. Action selection itself never updates Q-values.

`train.py` trains one shared agent across the three training scenarios and
saves the Q-table and per-episode diagnostics. `plot_training.py` plots the
learning curves and action frequencies. `evaluate.py` loads a read-only saved
table and compares greedy control against action 0 on paired independent cases.
Run the agent checks without SUMO using `python -m unittest discover -s tests -v`.

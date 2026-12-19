"""Tabular Q-learning for the environment's four queue categories.

Call decay_epsilon() exactly once after each completed training episode,
never after individual transitions. Evaluation uses training=False and
does not call update() or decay_epsilon().
"""

from pathlib import Path

import numpy as np

from config import (
    DISCOUNT_FACTOR,
    EPSILON_DECAY,
    EPSILON_MIN,
    EPSILON_START,
    LEARNING_RATE,
    Q_TABLE_FILE,
)


class QLearningAgent:
    N_STATES = 81
    N_ACTIONS = 3

    def __init__(self, seed=None):
        """Initialize settings and a zero Q-table.

        When called:
            Automatically when creating QLearningAgent(seed=...), before episodes.
        Args:
            seed: Optional integer seed for reproducible exploration.
        Returns:
            None.
        """
        self.alpha = LEARNING_RATE
        self.gamma = DISCOUNT_FACTOR
        self.epsilon = EPSILON_START
        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((self.N_STATES, self.N_ACTIONS), dtype=float)   # 81 * 3 array

    @staticmethod
    def state_index(state):
        """Convert a traffic state to a Q-table row.

        When called:
            Internally by select_action() and update() when accessing Q-values.
        Args:
            state: (north, south, east, west) categories, each 0, 1, or 2.
        Returns:
            Row index from 0 to 80.
        """
        north, south, east, west = state
        return 27 * north + 9 * south + 3 * east + west

    def select_action(self, state, training=True):
        """Choose an action; greedy ties favor the lowest action index.

        When called:
            Before each environment.step(), in training or evaluation.
        Args:
            state: Four queue categories in north/south/east/west order.
            training: If True, allow epsilon-greedy exploration; else act greedily.
        Returns:
            Action index: 0 balanced, 1 north-south, or 2 east-west priority.
        """
        index = self.state_index(state)
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.N_ACTIONS))
        return int(np.argmax(self.q_table[index]))

    def update(self, state, action, reward, next_state, done):
        """Update one Q-value, using reward alone for a terminal transition.

        When called:
            After every environment.step() during training, including the last step.
            Do not call during evaluation.
        Args:
            state: Four queue categories before the action.
            action: Selected timing-plan index (0, 1, or 2).
            reward: Reward received after the action.
            next_state: Four resulting queue categories; unused when done=True.
            done: True for the final transition, including the episode time limit.
        Returns:
            None; updates the Q-table in place.
        """
        index = self.state_index(state)
        target = reward
        if not done:
            next_index = self.state_index(next_state)
            target += self.gamma * np.max(self.q_table[next_index])
        current = self.q_table[index, action]
        self.q_table[index, action] += self.alpha * (target - current)

    def decay_epsilon(self):
        """Reduce epsilon once AFTER each completed training episode.

        When called:
            Once after the final update of a training episode, never during evaluation.
        Args:
            None.
        Returns:
            None; updates epsilon without going below EPSILON_MIN.
        """
        self.epsilon = max(EPSILON_MIN, self.epsilon * EPSILON_DECAY)

    def save(self, path=Q_TABLE_FILE):
        """Save Q-values only, without epsilon or random-generator state.

        When called:
            After training, or when saving an intermediate Q-table checkpoint.
        Args:
            path: Output .npy path; defaults to Q-tables/q_table.npy.
        Returns:
            None; writes the Q-table to disk.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.q_table, allow_pickle=False)

    def load(self, path=Q_TABLE_FILE):
        """Load validated Q-values, keeping epsilon and random-generator state.

        When called:
            After creating the agent, before evaluating or further training a saved table.
        Args:
            path: Input .npy path; defaults to Q-tables/q_table.npy.
        Returns:
            None; replaces the current Q-table.
        """
        table = np.load(path, allow_pickle=False).astype(float)
        if table.shape != (self.N_STATES, self.N_ACTIONS) or not np.isfinite(table).all():
            raise ValueError("Q-table must be a finite numeric array of shape (81, 3).")
        self.q_table = table

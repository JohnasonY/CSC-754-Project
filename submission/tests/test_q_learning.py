"""Agent behavior checks; no running SUMO simulation is needed."""

import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np

from agents.q_learning import QLearningAgent
from config import Q_TABLE_FILE


class QLearningAgentTests(unittest.TestCase):
    def test_initial_table_and_all_state_indices(self):
        agent = QLearningAgent()
        self.assertEqual(agent.q_table.shape, (81, 3))
        self.assertTrue(np.all(agent.q_table == 0))
        states = itertools.product(range(3), repeat=4)
        self.assertEqual([agent.state_index(s) for s in states], list(range(81)))

    def test_greedy_selection_and_ties(self):
        agent = QLearningAgent()
        state = (0, 0, 0, 0)
        self.assertEqual(agent.select_action(state, training=False), 0)
        agent.q_table[0] = [-3, -1, -1]
        self.assertEqual(agent.select_action(state, training=False), 1)
        agent.q_table[0, 2] = 2
        self.assertEqual(agent.select_action(state, training=False), 2)
        self.assertEqual(agent.epsilon, 1.0)

    def test_seeded_exploration_and_zero_epsilon(self):
        first, second = QLearningAgent(seed=42), QLearningAgent(seed=42)
        state = (0, 0, 0, 0)
        # Evaluation must not change the following exploration sequence.
        first.select_action(state, training=False)
        actions = [first.select_action(state) for _ in range(100)]
        self.assertEqual(actions, [second.select_action(state) for _ in range(100)])
        self.assertEqual(set(actions), {0, 1, 2})
        greedy = QLearningAgent()
        greedy.epsilon = 0
        greedy.q_table[0] = [0, 5, 1]
        self.assertEqual({greedy.select_action(state) for _ in range(20)}, {1})

    def test_nonterminal_update(self):
        agent = QLearningAgent()
        agent.q_table[0, 1] = 2
        agent.q_table[1] = [3, 10, 4]
        agent.update((0, 0, 0, 0), 1, -3, (0, 0, 0, 1), False)
        self.assertAlmostEqual(agent.q_table[0, 1], 2.45)
        self.assertEqual(np.count_nonzero(agent.q_table[0]), 1)
        np.testing.assert_array_equal(agent.q_table[1], [3, 10, 4])

    def test_terminal_update_does_not_bootstrap(self):
        agent = QLearningAgent()
        agent.q_table[1] = [100, 200, 300]
        agent.q_table[0, 1] = 2
        agent.update((0, 0, 0, 0), 1, -3, (0, 0, 0, 1), True)
        self.assertAlmostEqual(agent.q_table[0, 1], 1.5)
        agent.update((0, 0, 0, 0), 2, -3, None, True)
        self.assertAlmostEqual(agent.q_table[0, 2], -0.3)

    def test_epsilon_changes_only_on_explicit_episode_decay(self):
        agent = QLearningAgent(seed=1)
        for _ in range(36):
            action = agent.select_action((0, 0, 0, 0))
            agent.update((0, 0, 0, 0), action, -1, (0, 0, 0, 0), False)
        self.assertEqual(agent.epsilon, 1.0)
        agent.decay_epsilon()
        self.assertAlmostEqual(agent.epsilon, 0.99)
        for _ in range(1000):
            agent.decay_epsilon()
        self.assertEqual(agent.epsilon, 0.05)

    def test_save_load_and_reject_invalid_tables(self):
        self.assertEqual(Q_TABLE_FILE.name, "q_table.npy")
        self.assertEqual(Q_TABLE_FILE.parent.name, "Q-tables")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "Q-tables" / "q_table.npy"
            source = QLearningAgent()
            source.q_table[:] = np.arange(243).reshape(81, 3) / 10
            source.save(path)
            restored = QLearningAgent()
            restored.load(path)
            np.testing.assert_array_equal(restored.q_table, source.q_table)
            for invalid in [np.zeros((80, 3)), np.full((81, 3), np.nan),
                            np.full((81, 3), np.inf), np.full((81, 3), "bad")]:
                np.save(path, invalid)
                with self.assertRaises(ValueError):
                    restored.load(path)
                np.testing.assert_array_equal(restored.q_table, source.q_table)


if __name__ == "__main__":
    unittest.main()

"""Training orchestration checks using a short environment stub, without SUMO."""

from collections import Counter
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from agents.q_learning import QLearningAgent
from train import make_schedule, run_episode, train


class FakeEnvironment:
    def reset(self, route_file, seed, gui=False):
        self.steps = 0
        self.closed = False
        assert gui is False
        return (0, 0, 0, 0)

    def step(self, action):
        self.steps += 1
        return (0, 0, 0, 0), -2.0, self.steps == 2, {
            'episode_average_queue': 2.0, 'total_arrived': self.steps * 3,
            'decisions': self.steps, 'elapsed_seconds': self.steps * 100,
            'total_departed': 8, 'vehicles_in_network': 2, 'pending_vehicles': 1,
        }

    def close(self):
        self.closed = True


class TrainingTests(unittest.TestCase):
    def test_reproducible_balanced_schedule_and_explicit_seeds(self):
        cases = make_schedule(200, 42, 1000)
        self.assertEqual(cases, make_schedule(200, 42, 1000))
        counts = Counter(c['scenario'] for c in cases)
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        self.assertEqual([c['seed'] for c in cases], list(range(1000, 1200)))
        for args in [(0, 42, 1000), (1, 42, -1), (2, 42, 2147483647)]:
            with self.assertRaises(ValueError):
                make_schedule(*args)

    def test_shared_learning_terminal_transition_and_episode_decay(self):
        env, agent = FakeEnvironment(), QLearningAgent(seed=42)
        original_table = agent.q_table
        with patch.object(agent, 'update', wraps=agent.update) as update, patch.object(
                agent, 'decay_epsilon', wraps=agent.decay_epsilon) as decay:
            first = run_episode(env, agent, make_schedule(2, 42, 1000)[0])
            self.assertEqual(first['epsilon'], 1.0)
            self.assertEqual(first['episode_reward'], -4.0)
            self.assertEqual(first['completed_trips'], 6)
            self.assertEqual(sum(first[f'action_{i}_count'] for i in range(3)), 2)
            self.assertEqual([c.args[-1] for c in update.call_args_list], [False, True])
            self.assertEqual(decay.call_count, 1)
            self.assertTrue(env.closed)
            old = agent.q_table.copy()
            second = run_episode(env, agent, make_schedule(2, 42, 1000)[1])
            self.assertEqual(second['epsilon'], 0.99)
            self.assertIs(agent.q_table, original_table)
            self.assertFalse(np.array_equal(agent.q_table, old))
            self.assertEqual(decay.call_count, 2)

    def test_cleanup_on_failure_without_epsilon_decay(self):
        env, agent = FakeEnvironment(), QLearningAgent()
        with patch.object(env, 'step', side_effect=RuntimeError('failed')):
            with self.assertRaises(RuntimeError):
                run_episode(env, agent, make_schedule(1, 42, 1000)[0])
        self.assertTrue(env.closed)
        self.assertEqual(agent.epsilon, 1.0)

    def test_csv_settings_and_saved_table_match_completed_run(self):
        with tempfile.TemporaryDirectory() as directory, patch('train.SUMOEnvironment', FakeEnvironment), patch(
                'train.subprocess.run') as run:
            run.return_value.stdout = 'SUMO test stub'
            output = Path(directory)
            table = output / 'q_table.npy'
            csv_path = train(3, 42, 1000, output, table)
            with csv_path.open(newline='') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            settings = json.loads((output / 'training_settings.json').read_text())
            self.assertEqual(settings['status'], 'complete')
            self.assertEqual(settings['episodes_completed'], 3)
            self.assertAlmostEqual(settings['epsilon_after_last_episode'], 0.99**3)
            self.assertEqual(np.load(table).shape, (81, 3))
            self.assertTrue(np.any(np.load(table)))
            with self.assertRaises(FileExistsError):
                train(3, 42, 1000, output, table)

    def test_failed_run_preserves_completed_episode_outputs(self):
        class FailingEnvironment(FakeEnvironment):
            resets = 0

            def reset(self, *args, **kwargs):
                self.resets += 1
                if self.resets == 2:
                    raise RuntimeError('second episode failed')
                return super().reset(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, patch(
                'train.SUMOEnvironment', FailingEnvironment), patch('train.subprocess.run') as run:
            run.return_value.stdout = 'SUMO test stub'
            output = Path(directory)
            table = output / 'q_table.npy'
            with self.assertRaisesRegex(RuntimeError, 'second episode failed'):
                train(3, 42, 1000, output, table)
            settings = json.loads((output / 'training_settings.json').read_text())
            self.assertEqual(settings['status'], 'failed')
            self.assertEqual(settings['episodes_completed'], 1)
            with (output / 'training.csv').open(newline='') as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 1)
            self.assertTrue(np.isfinite(np.load(table)).all())

    def test_resume_matches_uninterrupted_run_when_rng_is_available(self):
        with tempfile.TemporaryDirectory() as directory, patch('train.SUMOEnvironment', FakeEnvironment), patch(
                'train.subprocess.run') as run:
            run.return_value.stdout = 'SUMO test stub'
            root = Path(directory)
            first, resumed, full = (root / name for name in ('first', 'resumed', 'full'))
            train(2, 42, 1000, first, first / 'q_table.npy')
            source_bytes = (first / 'q_table.npy').read_bytes()
            train(5, 42, 1000, resumed, resumed / 'q_table.npy',
                  resume_table=first / 'q_table.npy', resume_settings=first / 'training_settings.json',
                  resume_csv=first / 'training.csv')
            train(5, 42, 1000, full, full / 'q_table.npy')
            np.testing.assert_array_equal(np.load(resumed / 'q_table.npy'), np.load(full / 'q_table.npy'))
            with (resumed / 'training.csv').open(newline='') as handle:
                resumed_rows = list(csv.DictReader(handle))
            with (full / 'training.csv').open(newline='') as handle:
                full_rows = list(csv.DictReader(handle))
            self.assertEqual(resumed_rows, full_rows)
            settings = json.loads((resumed / 'training_settings.json').read_text())
            full_settings = json.loads((full / 'training_settings.json').read_text())
            self.assertEqual(settings['rng_resume_mode'], 'restored')
            self.assertEqual(settings['episodes_previously_completed'], 2)
            self.assertEqual(settings['episodes_completed'], 5)
            self.assertEqual(settings['agent_rng_state'], full_settings['agent_rng_state'])
            self.assertEqual((first / 'q_table.npy').read_bytes(), source_bytes)

    def test_legacy_resume_restores_table_epsilon_and_labels_new_rng(self):
        with tempfile.TemporaryDirectory() as directory, patch('train.SUMOEnvironment', FakeEnvironment), patch(
                'train.subprocess.run') as run:
            run.return_value.stdout = 'SUMO test stub'
            root = Path(directory)
            first, resumed = root / 'first', root / 'resumed'
            train(2, 42, 1000, first, first / 'q_table.npy')
            source_settings = first / 'training_settings.json'
            parent = json.loads(source_settings.read_text())
            del parent['agent_rng_state']
            source_settings.write_text(json.dumps(parent))
            expected = QLearningAgent(seed=43)
            expected.load(first / 'q_table.npy')
            expected.epsilon = parent['epsilon_after_last_episode']
            run_episode(FakeEnvironment(), expected, make_schedule(3, 42, 1000)[2])
            train(3, 42, 1000, resumed, resumed / 'q_table.npy', resume_table=first / 'q_table.npy',
                  resume_settings=source_settings, resume_csv=first / 'training.csv')
            np.testing.assert_array_equal(np.load(resumed / 'q_table.npy'), expected.q_table)
            settings = json.loads((resumed / 'training_settings.json').read_text())
            self.assertEqual(settings['rng_resume_mode'], 'reseeded_legacy')
            self.assertEqual(settings['agent_seed'], 43)
            self.assertAlmostEqual(settings['continuation_epsilon_start'], 0.99**2)

    def test_resume_rejects_changed_settings_parent_overwrite_and_reserved_seeds(self):
        with tempfile.TemporaryDirectory() as directory, patch('train.SUMOEnvironment', FakeEnvironment), patch(
                'train.subprocess.run') as run:
            run.return_value.stdout = 'SUMO test stub'
            root = Path(directory)
            source = root / 'source'
            train(2, 42, 1000, source, source / 'q_table.npy')
            kwargs = {'resume_table': source / 'q_table.npy', 'resume_settings': source / 'training_settings.json',
                      'resume_csv': source / 'training.csv'}
            with self.assertRaisesRegex(ValueError, 'separate output paths'):
                train(3, 42, 1000, source, source / 'q_table.npy', True, **kwargs)
            with patch('config.LEARNING_RATE', 0.2):
                with self.assertRaisesRegex(ValueError, 'Resume setting changed'):
                    train(3, 42, 1000, root / 'bad', root / 'bad.npy', **kwargs)
            with self.assertRaisesRegex(ValueError, 'overlap reserved'):
                train(1, 42, 2000, root / 'bad', root / 'bad.npy')


if __name__ == '__main__':
    unittest.main()

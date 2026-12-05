"""Frozen-policy, paired-input, and held-out demand checks without SUMO."""

import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from agents.q_learning import QLearningAgent
import config
from evaluate import WAIT_FIELDS, digest, evaluate, load_cases, pair_results, run_controller, waiting_metrics


class FakeEnvironment:
    resets = []
    closed_count = 0

    def reset(self, route_file, seed, gui=False, tripinfo_output=None):
        self.__class__.resets.append((str(route_file), seed, gui))
        self.steps = 0
        self.tripinfo_output = tripinfo_output
        return (0, 0, 0, 0)

    def step(self, action):
        self.steps += 1
        queue = 2 - 0.5 * action
        return (0, 0, 0, 0), -queue, self.steps == 36, {
            'episode_average_queue': queue, 'total_arrived': 1180,
            'total_departed': 1190, 'vehicles_in_network': 10, 'pending_vehicles': 3,
            'elapsed_seconds': 100 * self.steps, 'decisions': self.steps,
        }

    def close(self):
        if self.tripinfo_output is not None:
            Path(self.tripinfo_output).write_text('<tripinfos>' + ''.join(
                f'<tripinfo id="flow_N_straight.{i}" depart="0" waitingTime="{i % 3}" />'
                for i in range(1190)) + '</tripinfos>')
            self.tripinfo_output = None
            self.__class__.closed_count += 1


class EvaluationTests(unittest.TestCase):
    def test_cases_are_separate_and_native_configs_resolve(self):
        validation, _, _ = load_cases(config.EVALUATION_CASES_FILE, 'validation', config.EVALUATION_TRAINING_SETTINGS_FILE)
        final, _, _ = load_cases(config.EVALUATION_CASES_FILE, 'evaluation', config.EVALUATION_TRAINING_SETTINGS_FILE)
        self.assertEqual(len(validation), 15)
        self.assertEqual(len(final), 15)
        self.assertTrue({c['seed'] for c in validation}.isdisjoint(c['seed'] for c in final))
        for group in (validation, final):
            for scenario in config.SCENARIOS:
                self.assertEqual(sum(c['scenario'] == scenario for c in group), 5)
            for case in group:
                self.assertEqual(sum(case['approach_counts_n_s_e_w']), 1200)
                self.assertEqual(case['expected_vehicles'], 1200)
                flows = ET.parse(config.PROJECT_DIR / case['route_file']).getroot().findall('flow')
                self.assertEqual(len(flows), 12)
                self.assertEqual(sum(int(f.get('number')) for f in flows), 1200)

    def test_rejects_training_seed_and_duplicate_demand(self):
        manifest = json.loads(config.EVALUATION_CASES_FILE.read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cases.json'
            bad = copy.deepcopy(manifest)
            bad['cases'][0]['seed'] = 1000
            path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, 'separate from training'):
                load_cases(path, 'validation', config.EVALUATION_TRAINING_SETTINGS_FILE)
            bad = copy.deepcopy(manifest)
            demand = Path(directory) / 'renamed_training.rou.xml'
            demand.write_bytes(config.SCENARIOS['balanced'].read_bytes())
            bad['cases'][0]['route_file'] = str(demand)
            bad['cases'][0]['route_sha256'] = digest(demand)
            path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, 'Demand schedules must differ'):
                load_cases(path, 'validation', config.EVALUATION_TRAINING_SETTINGS_FILE)

    def test_greedy_policy_no_exploration_and_cleanup_on_error(self):
        cases, _, _ = load_cases(config.EVALUATION_CASES_FILE, 'validation', config.EVALUATION_TRAINING_SETTINGS_FILE)
        agent = QLearningAgent(seed=42)
        agent.q_table[0] = [-10, -1, -5]
        before_rng = copy.deepcopy(agent.rng.bit_generator.state)
        FakeEnvironment.closed_count = 0
        with patch('evaluate.SUMOEnvironment', FakeEnvironment):
            row = run_controller(cases[0], 'trained', agent)
        self.assertEqual(row['action_1_count'], 36)
        self.assertEqual(row['unfinished_demand'], 20)
        self.assertEqual(row['not_departed'], 10)
        self.assertEqual(agent.rng.bit_generator.state, before_rng)
        self.assertEqual(agent.epsilon, 1.0)
        self.assertEqual(FakeEnvironment.closed_count, 1)
        with patch('evaluate.SUMOEnvironment', FakeEnvironment), patch.object(
                FakeEnvironment, 'step', side_effect=RuntimeError('simulation failure')):
            with self.assertRaises(RuntimeError):
                run_controller(cases[0], 'trained', agent)
        self.assertEqual(FakeEnvironment.closed_count, 2)

    def test_complete_paired_run_preserves_model_and_never_learns(self):
        FakeEnvironment.resets = []
        before_hash = digest(config.EVALUATION_Q_TABLE_FILE)
        with tempfile.TemporaryDirectory() as directory, patch('evaluate.SUMOEnvironment', FakeEnvironment), patch(
                'evaluate.subprocess.run') as run, patch.object(
                QLearningAgent, 'update', side_effect=AssertionError('Learning during evaluation')), patch.object(
                QLearningAgent, 'decay_epsilon', side_effect=AssertionError('Decay during evaluation')):
            run.return_value.stdout = 'SUMO test stub'
            summary = evaluate(output_dir=directory)
            self.assertEqual(summary['paired_cases'], 15)
            self.assertEqual(len(FakeEnvironment.resets), 30)
            for i in range(0, 30, 2):
                self.assertEqual(FakeEnvironment.resets[i], FakeEnvironment.resets[i+1])
                self.assertFalse(FakeEnvironment.resets[i][2])
            with (Path(directory) / 'runs.csv').open(newline='') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 30)
            self.assertTrue(all(int(r['action_0_count']) == 36 for r in rows if r['controller'] == 'baseline'))
            settings = json.loads((Path(directory) / 'settings.json').read_text())
            self.assertEqual(settings['status'], 'complete')
            self.assertTrue(settings['q_table_unchanged'])
            self.assertEqual(settings['q_table_sha256_before'], before_hash)
            self.assertEqual(settings['q_table_sha256_after'], before_hash)
            with self.assertRaises(FileExistsError):
                evaluate(output_dir=directory)
        self.assertEqual(digest(config.EVALUATION_Q_TABLE_FILE), before_hash)

    def test_percentage_and_zero_baseline(self):
        case = {'id': 'test', 'split': 'validation', 'scenario': 'balanced', 'seed': 2000}
        baseline = {'average_queue': 10, 'completed_trips': 100, 'unfinished_demand': 20,
                    **dict.fromkeys(WAIT_FIELDS, 0)}
        trained = {'average_queue': 8, 'completed_trips': 105, 'unfinished_demand': 15,
                   **dict.fromkeys(WAIT_FIELDS, 0)}
        row = pair_results(case, baseline, trained)
        self.assertEqual(row['queue_reduction_percent'], 20)
        self.assertEqual(row['queue_difference_trained_minus_baseline'], -2)
        self.assertEqual(row['completed_trips_difference'], 5)
        baseline['average_queue'] = 0
        self.assertIsNone(pair_results(case, baseline, trained)['queue_reduction_percent'])

    def test_waiting_time_includes_unfinished_and_zero_wait_vehicles(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trips.xml'
            path.write_text('''<tripinfos>
                <tripinfo id="flow_N_straight.0" depart="0" arrival="20" waitingTime="0"/>
                <tripinfo id="flow_N_straight.1" depart="1" arrival="-1" waitingTime="30"/>
                <tripinfo id="flow_S_left.0" depart="2" arrival="30" waitingTime="6"/>
                </tripinfos>''')
            values = waiting_metrics(path, config.ROUTES_DIR / 'validation/balanced_01.rou.xml', 3)
            self.assertEqual(values['average_waiting_time'], 12)
            self.assertEqual(values['average_waiting_time_north'], 15)
            self.assertEqual(values['average_waiting_time_south'], 6)
            self.assertIsNone(values['average_waiting_time_east'])
            self.assertEqual(values['longest_waiting_time'], 30)
            with self.assertRaisesRegex(ValueError, 'every departed vehicle'):
                waiting_metrics(path, config.ROUTES_DIR / 'validation/balanced_01.rou.xml', 4)


if __name__ == '__main__':
    unittest.main()

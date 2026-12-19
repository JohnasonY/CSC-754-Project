"""Matched three-checkpoint metric integrity and CSV checks."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import config
from compare_checkpoints import EPISODES, METRICS, compare, load_comparison


class CheckpointComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.directories = [self.root / str(e) for e in EPISODES]
        source = config.RESULTS_DIR / 'validation'
        settings = json.loads((source / 'settings.json').read_text())
        with (source / 'paired.csv').open(newline='') as handle:
            original = list(csv.DictReader(handle))
        for index, directory in enumerate(self.directories):
            directory.mkdir()
            (directory / 'settings.json').write_text(json.dumps(settings))
            rows = []
            for item in original:
                row = {key: item[key] for key in ('case_id', 'scenario', 'split', 'seed')}
                for metric in METRICS:
                    row[f'baseline_{metric}'] = 100 if metric == 'completed_trips' else 10
                    row[f'trained_{metric}'] = 100 + index if metric == 'completed_trips' else 10 - index
                rows.append(row)
            self.write_rows(directory, rows)

    def write_rows(self, directory, rows):
        with (directory / 'paired.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def change_row(self, change):
        directory = self.directories[-1]
        with (directory / 'paired.csv').open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        change(rows)
        self.write_rows(directory, rows)

    def test_csv_preserves_all_metrics_and_checkpoint_order(self):
        output = self.root / 'comparison'
        compare(self.directories, output)
        self.assertEqual([p.name for p in output.iterdir()], ['paired.csv'])
        with (output / 'paired.csv').open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 45)
        self.assertEqual([int(rows[i]['training_episodes']) for i in (0, 15, 30)], [200, 400, 600])
        selected = [r for r in rows if r['scenario'] == 'balanced' and r['training_episodes'] == '600']
        self.assertEqual(len(selected), 5)
        for row in selected:
            for metric in METRICS:
                self.assertEqual(float(row[metric]), 102 if metric == 'completed_trips' else 8)
            self.assertEqual(set(row), {'case_id', 'scenario', 'seed', 'training_episodes', *METRICS})
        with self.assertRaises(FileExistsError):
            compare(self.directories, output)

    def test_baseline_columns_are_not_required_or_exported(self):
        self.change_row(lambda rows: [row.pop(key) for row in rows
                                     for key in list(row) if key.startswith('baseline_')])
        rows, _ = load_comparison(self.directories)
        self.assertEqual(len(rows), 45)
        self.assertTrue(all(not key.startswith('baseline_') for row in rows for key in row))

    def test_rejects_missing_waiting_metrics_with_rerun_guidance(self):
        self.change_row(lambda rows: [row.pop('trained_longest_waiting_time') for row in rows])
        with self.assertRaisesRegex(ValueError, '--rerun'):
            load_comparison(self.directories)

    def test_rejects_invalid_values_and_missing_cases(self):
        self.change_row(lambda rows: rows[0].update(trained_average_waiting_time='nan'))
        with self.assertRaisesRegex(ValueError, 'Invalid metric'):
            load_comparison(self.directories)
        self.change_row(lambda rows: rows.pop(0))
        with self.assertRaisesRegex(ValueError, 'incomplete cases'):
            load_comparison(self.directories)

    def test_rejects_different_conditions_and_final_split(self):
        path = self.directories[-1] / 'settings.json'
        settings = json.loads(path.read_text())
        settings['episode_seconds'] = 7200
        path.write_text(json.dumps(settings))
        with self.assertRaisesRegex(ValueError, 'different conditions'):
            load_comparison(self.directories)
        settings['split'] = 'evaluation'
        path.write_text(json.dumps(settings))
        with self.assertRaisesRegex(ValueError, 'final evaluation stays reserved'):
            load_comparison(self.directories)


if __name__ == '__main__':
    unittest.main()

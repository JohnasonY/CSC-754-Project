"""Reject comparisons whose validation conditions or baselines differ."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import config
from compare_checkpoints import load_comparison


class CheckpointComparisonTests(unittest.TestCase):
    def test_same_results_have_zero_difference(self):
        reference = config.RESULTS_DIR / 'validation'
        rows, _ = load_comparison(reference, reference)
        self.assertEqual(len(rows), 15)
        self.assertTrue(all(row['queue_difference_candidate_minus_reference'] == 0 for row in rows))
        self.assertTrue(all(row['reference_completed_trips'] == row['candidate_completed_trips'] for row in rows))

    def test_rejects_different_baseline(self):
        reference = config.RESULTS_DIR / 'validation'
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            (target / 'settings.json').write_bytes((reference / 'settings.json').read_bytes())
            with (reference / 'paired.csv').open(newline='') as handle:
                rows = list(csv.DictReader(handle))
            rows[0]['baseline_average_queue'] = str(float(rows[0]['baseline_average_queue']) + 1)
            with (target / 'paired.csv').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, 'Matched baseline queue differs'):
                load_comparison(reference, target)

    def test_rejects_different_conditions_and_final_split(self):
        reference = config.RESULTS_DIR / 'validation'
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            settings = json.loads((reference / 'settings.json').read_text())
            settings['episode_seconds'] = 7200
            (target / 'settings.json').write_text(json.dumps(settings))
            with self.assertRaisesRegex(ValueError, 'different conditions'):
                load_comparison(reference, target)
            settings['split'] = 'evaluation'
            (target / 'settings.json').write_text(json.dumps(settings))
            with self.assertRaisesRegex(ValueError, 'final evaluation stays reserved'):
                load_comparison(reference, target)


if __name__ == '__main__':
    unittest.main()

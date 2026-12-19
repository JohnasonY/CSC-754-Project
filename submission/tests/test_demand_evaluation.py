"""Check held-out scaling and aggregation without running final evaluation."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import config
from evaluate import RUN_FIELDS, digest, load_cases
from evaluate_demand import DEMANDS, TABLE_PATH, TRAINING_SETTINGS, export_results, prepare_scaled_manifest


class DemandEvaluationTests(unittest.TestCase):
    def test_scaled_cases_preserve_everything_except_counts(self):
        original = json.loads(config.EVALUATION_CASES_FILE.read_text())
        sources = {c['id']: c for c in original['cases'] if c['split'] == 'evaluation'}
        before = {config.PROJECT_DIR / c['route_file']: c['route_sha256'] for c in sources.values()}
        with tempfile.TemporaryDirectory() as temporary:
            for demand in (2400, 4800):
                destination = Path(temporary) / str(demand)
                manifest = prepare_scaled_manifest(demand, destination)
                self.assertEqual(prepare_scaled_manifest(demand, destination), manifest)
                cases, _, _ = load_cases(manifest, 'evaluation', TRAINING_SETTINGS)
                self.assertEqual(len(cases), 15)
                for case in cases:
                    source = sources[case['source_case_id']]
                    self.assertEqual(case['seed'], source['seed'])
                    self.assertEqual(case['expected_vehicles'], demand)
                    self.assertEqual(case['approach_counts_n_s_e_w'],
                                     [n * (demand // 1200) for n in source['approach_counts_n_s_e_w']])
                    old = ET.parse(config.PROJECT_DIR / source['route_file']).getroot()
                    new = ET.parse(config.PROJECT_DIR / case['route_file']).getroot()
                    for a, b in zip(old, new):
                        attributes = dict(b.attrib)
                        if b.tag == 'flow':
                            self.assertEqual(int(attributes['number']), int(a.get('number')) * (demand // 1200))
                            attributes['number'] = a.get('number')
                        self.assertEqual(a.tag, b.tag)
                        self.assertEqual(a.attrib, attributes)
                route = config.PROJECT_DIR / cases[0]['route_file']
                route.write_bytes(route.read_bytes() + b'\n')
                with self.assertRaises(FileExistsError):
                    prepare_scaled_manifest(demand, destination)
        self.assertTrue(all(digest(p) == expected for p, expected in before.items()))
        self.assertEqual(prepare_scaled_manifest(1200), config.EVALUATION_CASES_FILE)

    def test_table_uses_case_means_and_worst_observed_wait(self):
        source = json.loads(config.EVALUATION_CASES_FILE.read_text())
        cases = [c for c in source['cases'] if c['split'] == 'evaluation']
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for demand in DEMANDS:
                directory = root / str(demand)
                directory.mkdir()
                (directory / 'settings.json').write_text(json.dumps({
                    'status': 'complete', 'split': 'evaluation', 'q_table_unchanged': True,
                    'q_table_sha256_before': digest(TABLE_PATH), 'cases': cases,
                }))
                rows = []
                for i, case in enumerate(cases):
                    for controller in ('baseline', 'trained'):
                        row = dict.fromkeys(RUN_FIELDS, 0)
                        row.update(case_id=case['id'], seed=case['seed'], expected_vehicles=demand,
                                   controller=controller, elapsed_seconds=3600,
                                   average_queue=i, average_waiting_time=i * 2,
                                   longest_waiting_time=50 + i, completed_trips=100 + i)
                        rows.append(row)
                with (directory / 'runs.csv').open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=RUN_FIELDS)
                    writer.writeheader()
                    writer.writerows(rows)
            table = export_results(root)
            self.assertEqual(len(table), 3)
            self.assertEqual(table[0]['baseline_average_queue'], 7)
            self.assertEqual(table[0]['q_learning_400_average_waiting_time'], 14)
            self.assertEqual(table[0]['baseline_longest_waiting_time'], 64)
            self.assertEqual(table[0]['q_learning_400_completed_trips'], 107)
            with (root / 'case_results.csv').open(newline='') as handle:
                details = list(csv.DictReader(handle))
            self.assertEqual(len(details), 90)
            self.assertEqual({r['controller'] for r in details}, {'baseline', 'q_learning_400'})
            with self.assertRaises(FileExistsError):
                export_results(root)


if __name__ == '__main__':
    unittest.main()

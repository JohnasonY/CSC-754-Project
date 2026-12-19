"""Export five traffic metrics for frozen 200/400/600-episode checkpoints to CSV.

Use --rerun to collect waiting times absent from legacy validation results.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import config

EPISODES = (200, 400, 600)
DIRECTIONS = ('north', 'south', 'east', 'west')
METRICS = ('average_queue', 'average_waiting_time',
           *(f'average_waiting_time_{d}' for d in DIRECTIONS),
           'longest_waiting_time', 'completed_trips')
CONDITIONS = ('cases', 'network_sha256', 'manifest_sha256', 'episode_seconds',
              'cycle_seconds', 'simulation_step_seconds', 'queue_thresholds',
              'timing_plans', 'initial_conditions', 'sumo_version', 'metric_definitions')


def load_comparison(directories):
    """Require complete, frozen experiments with identical validation inputs."""
    if len(directories) != 3:
        raise ValueError('Supply validation directories for 200, 400, and 600 episodes.')
    directories = [Path(p) for p in directories]
    settings = [json.loads((p / 'settings.json').read_text()) for p in directories]
    for item in settings:
        if item['status'] != 'complete' or not item['q_table_unchanged']:
            raise ValueError('All comparisons must be complete with unchanged frozen tables.')
        if item['split'] != 'validation':
            raise ValueError('Use validation to select checkpoints; final evaluation stays reserved.')
        if item.get('learning') is not False or item.get('epsilon') != 0:
            raise ValueError('Comparisons require frozen greedy policies.')
        for key in CONDITIONS:
            if item[key] != settings[0][key]:
                raise ValueError(f'Comparisons use different conditions: {key}')
    tables = []
    expected = {case['id']: case for case in settings[0]['cases']}
    if not expected:
        raise ValueError('No validation cases supplied.')
    for directory in directories:
        with (directory / 'paired.csv').open(newline='', encoding='utf-8') as handle:
            reader = csv.DictReader(handle)
            missing = {f'trained_{m}' for m in METRICS} - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f'{directory} lacks required metrics: {sorted(missing)}. '
                                 'Use --rerun to collect all five metrics in new directories.')
            rows = list(reader)
        table = {r['case_id']: r for r in rows}
        if len(table) != len(rows):
            raise ValueError('Duplicate paired case IDs.')
        if table.keys() != expected.keys():
            raise ValueError('Comparisons have different or incomplete cases.')
        for case_id, row in table.items():
            case = expected[case_id]
            if (row['scenario'], row['split'], int(row['seed'])) != (case['scenario'], 'validation', case['seed']):
                raise ValueError(f'Case metadata differs: {case_id}')
            for metric in METRICS:
                key = f'trained_{metric}'
                try:
                    value = float(row[key])
                except (ValueError, TypeError) as error:
                    raise ValueError(f'Missing/non-numeric metric: {case_id}, {key}') from error
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f'Invalid metric: {case_id}, {key}')
                if metric == 'completed_trips' and (not value.is_integer() or value > case['expected_vehicles']):
                    raise ValueError(f'Invalid throughput: {case_id}')
                row[key] = value
        tables.append(table)
    rows = []
    for table, episodes in zip(tables, EPISODES):
        for case_id in expected:
            row = table[case_id]
            rows.append({'case_id': case_id, 'scenario': row['scenario'], 'seed': int(row['seed']),
                         'training_episodes': episodes,
                         **{m: row[f'trained_{m}'] for m in METRICS}})
    return rows, settings


def compare(directories, output_dir):
    """Write one CSV row per validation case and training checkpoint."""
    rows, _ = load_comparison(directories)
    output_dir = Path(output_dir)
    output_path = output_dir / 'paired.csv'
    if output_path.exists():
        raise FileExistsError('Comparison CSV exists; choose a new --output-dir.')
    output_dir.mkdir(parents=True, exist_ok=True)
    with output_path.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} case/checkpoint rows to {output_path.resolve()}')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for episodes in EPISODES:
        parser.add_argument(f'--dir-{episodes}', type=Path,
                            default=config.RESULTS_DIR / f'validation_{episodes}_metrics')
    parser.add_argument('--output-dir', type=Path, default=config.RESULTS_DIR / 'comparison_200_400_600')
    parser.add_argument('--rerun', action='store_true',
                        help='Collect all metrics on validation cases for all three frozen checkpoints.')
    args = parser.parse_args()
    directories = [getattr(args, f'dir_{e}') for e in EPISODES]
    if args.rerun:
        from evaluate import evaluate
        # Preflight every target to preserve existing experiment results.
        for directory in directories:
            if any((directory / name).exists() for name in ('runs.csv', 'paired.csv', 'settings.json', 'summary.json')):
                raise FileExistsError(f'{directory} contains results. Choose new --dir-200/400/600 paths.')
        if (args.output_dir / 'paired.csv').exists():
            raise FileExistsError('Comparison outputs exist; choose a new --output-dir.')
        for episodes, directory in zip(EPISODES, directories):
            training = (config.RESULTS_DIR / 'training_200_settings.json' if episodes == 200 else
                        config.RESULTS_DIR / f'training_{episodes}' / 'training_settings.json')
            evaluate(split='validation', table_path=config.PROJECT_DIR / 'Q-tables' / f'q_table_{episodes}_episodes.npy',
                     training_settings_path=training, output_dir=directory)
    compare(directories, args.output_dir)


if __name__ == '__main__':
    main()

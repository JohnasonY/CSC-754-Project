"""Compare two frozen model versions on exactly matched validation cases."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import config


def load_comparison(reference_dir, candidate_dir):
    directories = (Path(reference_dir), Path(candidate_dir))
    settings = [json.loads((path / 'settings.json').read_text()) for path in directories]
    for item in settings:
        if item['status'] != 'complete' or not item['q_table_unchanged']:
            raise ValueError('Both comparisons must be complete with unchanged frozen tables.')
        if item['split'] != 'validation':
            raise ValueError('Use validation results to compare/tune checkpoints; final evaluation stays reserved.')
    for key in ('cases', 'network_sha256', 'manifest_sha256', 'episode_seconds', 'cycle_seconds',
                'simulation_step_seconds', 'queue_thresholds', 'timing_plans', 'initial_conditions',
                'sumo_version', 'metric_definitions'):
        if settings[0][key] != settings[1][key]:
            raise ValueError(f'Comparisons use different conditions: {key}')
    tables = []
    for directory in directories:
        with (directory / 'paired.csv').open(newline='', encoding='utf-8') as handle:
            rows = list(csv.DictReader(handle))
        mapping = {row['case_id']: row for row in rows}
        if len(mapping) != len(rows):
            raise ValueError('Duplicate paired case IDs.')
        tables.append(mapping)
    if tables[0].keys() != tables[1].keys() or len(tables[0]) != len(settings[0]['cases']):
        raise ValueError('Comparisons have different or incomplete cases.')
    comparisons = []
    for case_id, first in tables[0].items():
        second = tables[1][case_id]
        for key in ('scenario', 'seed', 'split', 'baseline_completed_trips', 'baseline_unfinished_demand'):
            if first[key] != second[key]:
                raise ValueError(f'Matched baseline/case differs: {case_id}, {key}')
        baseline = float(first['baseline_average_queue'])
        if not math.isclose(baseline, float(second['baseline_average_queue']), abs_tol=1e-12, rel_tol=0):
            raise ValueError(f'Matched baseline queue differs: {case_id}')
        old, new = float(first['trained_average_queue']), float(second['trained_average_queue'])
        comparisons.append({
            'case_id': case_id, 'scenario': first['scenario'], 'seed': int(first['seed']),
            'baseline_average_queue': baseline, 'reference_average_queue': old,
            'candidate_average_queue': new, 'queue_difference_candidate_minus_reference': new-old,
            'queue_reduction_percent_vs_reference': 100*(old-new)/old if old else None,
            'reference_completed_trips': int(first['trained_completed_trips']),
            'candidate_completed_trips': int(second['trained_completed_trips']),
            'reference_unfinished_demand': int(first['trained_unfinished_demand']),
            'candidate_unfinished_demand': int(second['trained_unfinished_demand']),
        })
    return comparisons, settings


def compare(reference_dir, candidate_dir, output_dir, labels=('200 episodes', '400 episodes')):
    rows, settings = load_comparison(reference_dir, candidate_dir)
    output_dir = Path(output_dir)
    outputs = [output_dir / name for name in ('paired.csv', 'summary.json', 'comparison.png')]
    if any(path.exists() for path in outputs):
        raise FileExistsError('Comparison outputs exist; choose a new --output-dir.')
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {'split': 'validation', 'reference_label': labels[0], 'candidate_label': labels[1],
               'reference_q_table_sha256': settings[0]['q_table_sha256_before'],
               'candidate_q_table_sha256': settings[1]['q_table_sha256_before'],
               'scenarios': {}, 'note': 'Descriptive comparison on matched validation cases; final evaluation remains reserved.'}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True, constrained_layout=True)
    for column, scenario in enumerate(config.SCENARIOS):
        group = [row for row in rows if row['scenario'] == scenario]
        if not group:
            continue
        differences = [row['queue_difference_candidate_minus_reference'] for row in group]
        means = [mean(row[key] for row in group) for key in (
            'baseline_average_queue', 'reference_average_queue', 'candidate_average_queue')]
        summary['scenarios'][scenario] = {
            'paired_cases': len(group), 'baseline_mean_queue': means[0],
            'reference_mean_queue': means[1], 'candidate_mean_queue': means[2],
            'mean_paired_queue_difference': mean(differences),
            'sample_std_paired_queue_difference': stdev(differences) if len(group)>1 else None,
            'queue_improved_cases': sum(value<0 for value in differences),
            'queue_worse_cases': sum(value>0 for value in differences),
            'queue_tied_cases': sum(value==0 for value in differences),
            'reference_mean_completed_trips': mean(row['reference_completed_trips'] for row in group),
            'candidate_mean_completed_trips': mean(row['candidate_completed_trips'] for row in group),
            'reference_mean_unfinished_demand': mean(row['reference_unfinished_demand'] for row in group),
            'candidate_mean_unfinished_demand': mean(row['candidate_unfinished_demand'] for row in group),
        }
        for row in group:
            axes[column].plot([0,1,2], [row['baseline_average_queue'], row['reference_average_queue'],
                                      row['candidate_average_queue']], marker='o', alpha=0.55, linewidth=1)
        axes[column].plot([0,1,2], means, color='black', linewidth=2.5, linestyle='--', marker='o', label='Mean')
        axes[column].set(title=scenario, xticks=[0,1,2], xticklabels=['Baseline', *labels])
        axes[column].tick_params(axis='x', labelsize=9)
        axes[column].grid(axis='y', alpha=0.2)
        axes[column].legend()
    axes[0].set_ylabel('Mean total stopped incoming vehicles (lower is better)')
    fig.suptitle('Frozen model comparison: same validation demand, seed, duration and metrics')
    fig.savefig(outputs[2], dpi=160, bbox_inches='tight')
    plt.close(fig)
    with outputs[0].open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    outputs[1].write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-dir', type=Path, default=config.RESULTS_DIR / 'validation')
    parser.add_argument('--candidate-dir', type=Path, default=config.RESULTS_DIR / 'validation_400')
    parser.add_argument('--output-dir', type=Path, default=config.RESULTS_DIR / 'comparison_200_400')
    parser.add_argument('--reference-label', default='200 episodes')
    parser.add_argument('--candidate-label', default='400 episodes')
    args = parser.parse_args()
    compare(args.reference_dir, args.candidate_dir, args.output_dir,
            labels=(args.reference_label, args.candidate_label))

"""Compare legacy and proposed queue encodings on saved calibration cycles."""

import ast
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

import config
from evaluate import digest
from screen_demand import write_csv


ENCODINGS = {
    'legacy': (1.5, 2.2),
    'candidate': (1.5, 3.0, 5.0),
    'middle_3_25': (1.5, 3.25, 5.0),
    'middle_3_5': (1.5, 3.5, 5.0),
    'middle_3_75': (1.5, 3.75, 5.0),
    'recommended': (1.5, 3.5, 5.5),
    'upper_6': (1.5, 3.5, 6.0),
    'five_levels': (1.5, 2.2, 3.5, 5.5),
}
DIRECTIONS = ('north', 'south', 'east', 'west')
MATCHED_PLAN = {'balanced': 0, 'ns_heavy': 1, 'ew_heavy': 2}


def load_samples(medium):
    source_paths = [config.RESULTS_DIR / 'state_validation/cycles.csv', medium / 'cycles.csv',
                    config.RESULTS_DIR / 'demand_screening_3000_3600/cycles.csv',
                    config.RESULTS_DIR / 'demand_screening_3000_3600/ew_followup/cycles.csv']
    samples = []
    for index, path in enumerate(source_paths):
        with path.open(newline='', encoding='utf-8') as handle:
            for row in csv.DictReader(handle):
                demand = 1200 if index == 0 else int(row['demand'])
                if demand not in (1200, 2400, 3600):
                    continue
                queues = ast.literal_eval(row['average_queues']) if index == 0 else tuple(float(row['queue_' + d]) for d in DIRECTIONS)
                samples.append({
                    'source': str(path.relative_to(config.PROJECT_DIR)), 'demand': demand,
                    'scenario': row['scenario'], 'action': int(row['action']),
                    'seed': int(row['seed']), 'elapsed_seconds': int(row['elapsed_seconds']),
                    'queues': queues,
                })
    return samples, {str(path.relative_to(config.PROJECT_DIR)): digest(path) for path in source_paths}


def describe(group, thresholds):
    queues = np.asarray([row['queues'] for row in group])
    levels = np.searchsorted(thresholds, queues, side='right')
    states = Counter(map(tuple, levels.tolist()))
    common, count = states.most_common(1)[0]
    raw_difference = queues[:, :2].mean(axis=1) - queues[:, 2:].mean(axis=1)
    binned_difference = levels[:, :2].mean(axis=1) - levels[:, 2:].mean(axis=1)
    meaningful = np.abs(raw_difference) >= 0.5
    return {
        'cycles': len(group), 'distinct_states': len(states),
        'dominant_state': ''.join(map(str, common)), 'dominant_percent': 100 * count / len(group),
        'all_top_state_percent': 100 * np.mean(np.all(levels == len(thresholds), axis=1)),
        'directional_cycles': int(meaningful.sum()),
        'direction_sign_retained_percent': (100 * np.mean(np.sign(raw_difference[meaningful]) == np.sign(binned_difference[meaningful])) if meaningful.any() else None),
        **{f'mean_queue_{d}': float(queues[:, i].mean()) for i, d in enumerate(DIRECTIONS)},
    }


def analyze(medium):
    protocol = json.loads((medium / 'protocol.json').read_text(encoding='utf-8'))
    if protocol['status'] != 'complete' or not protocol['protected_inputs_unchanged']:
        raise ValueError('Require complete medium-demand calibration with unchanged inputs.')
    targets = [medium / name for name in ('threshold_comparison.csv', 'threshold_states.csv', 'threshold_analysis.json')]
    if any(path.exists() for path in targets):
        raise FileExistsError('Preserve existing encoding analysis.')
    samples, sources = load_samples(medium)
    summary = []
    for name, thresholds in ENCODINGS.items():
        for window, after in (('full_hour', 0), ('after_15_minutes', 900)):
            for demand in (1200, 2400, 3600):
                for scenario in MATCHED_PLAN:
                    for scope in ('all_plans', 'matched_plan'):
                        group = [r for r in samples if r['demand'] == demand and r['scenario'] == scenario
                                 and r['elapsed_seconds'] > after
                                 and (scope == 'all_plans' or r['action'] == MATCHED_PLAN[scenario])]
                        summary.append({
                            'encoding': name, 'thresholds': str(thresholds), 'window': window,
                            'demand': demand, 'scenario': scenario, 'scope': scope,
                            **describe(group, thresholds),
                        })
    write_csv(medium / 'threshold_comparison.csv', summary)
    encoded = []
    for row in samples:
        encoded.append({
            **{k: v for k, v in row.items() if k != 'queues'},
            **{f'queue_{d}': q for d, q in zip(DIRECTIONS, row['queues'])},
            **{f'{name}_state': ''.join(map(str, np.searchsorted(thresholds, row['queues'], side='right')))
               for name, thresholds in ENCODINGS.items()},
        })
    write_csv(medium / 'threshold_states.csv', encoded)
    analysis = {
        'status': 'complete', 'thresholds': ENCODINGS, 'sources_sha256': sources,
        'cycles': len(samples), 'script_sha256': digest(__file__),
        'direction_metric': 'For cycles with absolute NS-minus-EW per-approach average queue >=0.5 vehicles, compare sign of that difference before and after encoding. Ties after encoding lose the directional sign. This is an information-retention diagnostic, not an optimal-action label.',
        'weighting': 'Each summary is separate by demand and pattern. Initial low-demand traces use one seed per plan, medium three per plan, high three per plan plus five extra EW-favoring seeds. Do not interpret pooled rows as equally sampled demand levels.',
        'limitations': 'Threshold selection uses development traces with deterministic planned arrivals and fixed timing plans. No switching-policy trajectories, new learned-policy performance, held-out final evaluation or proof of optimal thresholds.',
        'active_configuration_changed': False, 'training_started': False,
    }
    (medium / 'threshold_analysis.json').write_text(json.dumps(analysis, indent=2) + '\n', encoding='utf-8')
    for row in summary:
        if row['encoding'] in ('candidate', 'recommended') and row['window'] == 'after_15_minutes' and row['scope'] == 'matched_plan':
            print(f"{row['encoding']:9} {row['demand']} {row['scenario']:9} dominant={row['dominant_state']} ({row['dominant_percent']:.1f}%) all_top={row['all_top_state_percent']:.1f}% direction_retained={row['direction_sign_retained_percent']}")
    return summary


if __name__ == '__main__':
    analyze(config.RESULTS_DIR / 'threshold_calibration_2400')

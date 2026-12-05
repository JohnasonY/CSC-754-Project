"""Evaluate fixed-time versus the frozen 400-episode policy at 1200/2400/4800 veh/h.

Reuse the reserved evaluation cases; scale only numbered flow counts for the
two larger demands. All runs start empty and last exactly 3600 seconds.
"""

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import xml.etree.ElementTree as ET

import config
from evaluate import RUN_FIELDS, digest, evaluate, load_cases
from prepare_evaluation_cases import xml_bytes

DEMANDS = (1200, 2400, 4800)
TABLE_PATH = config.PROJECT_DIR / 'Q-tables/q_table_400_episodes.npy'
TRAINING_SETTINGS = config.RESULTS_DIR / 'training_400/training_settings.json'
METRICS = ('average_queue', 'average_waiting_time', 'longest_waiting_time', 'completed_trips')


def project_path(path):
    try:
        return path.relative_to(config.PROJECT_DIR).as_posix()
    except ValueError:
        return str(path)


def config_path(path, parent):
    try:
        return os.path.relpath(path, parent).replace('\\', '/')
    except ValueError:  # A temporary test directory may be on another Windows drive.
        return path.as_posix()


def prepare_scaled_manifest(demand, destination=None):
    """Copy held-out evaluation inputs, preserving routes, timing, turns and seeds."""
    if demand not in DEMANDS:
        raise ValueError('Supported demands are 1200, 2400 and 4800 vehicles/hour.')
    if demand == 1200:
        return config.EVALUATION_CASES_FILE
    factor = demand // 1200
    destination = Path(destination or config.PROJECT_DIR / 'simulations/evaluation_scaled' / str(demand))
    manifest = copy.deepcopy(json.loads(config.EVALUATION_CASES_FILE.read_text()))
    manifest['source_manifest_sha256'] = digest(config.EVALUATION_CASES_FILE)
    manifest['demand_vehicles_per_hour'] = demand
    manifest['scale_factor'] = factor
    manifest['design'] = f'Original reserved evaluation cases; all flow counts multiplied by {factor}; otherwise unchanged.'
    cases = [c for c in manifest['cases'] if c['split'] == 'evaluation']
    if len(cases) != 15:
        raise ValueError('Expected 15 reserved evaluation cases.')
    outputs = {}
    for case in cases:
        source_route = config.PROJECT_DIR / case['route_file']
        if digest(source_route) != case['route_sha256'] or case['expected_vehicles'] != 1200:
            raise ValueError('Original evaluation demand changed.')
        case['source_case_id'] = case['id']
        case['source_route_sha256'] = case['route_sha256']
        case['id'] += f'_{demand}'
        route = destination / source_route.name
        root = ET.parse(source_route).getroot()
        for flow in root.findall('flow'):
            flow.set('number', str(int(flow.get('number')) * factor))
        outputs[route] = xml_bytes(root)
        case['route_file'] = project_path(route)
        case['route_sha256'] = hashlib.sha256(outputs[route]).hexdigest()
        case['expected_vehicles'] *= factor
        case['approach_counts_n_s_e_w'] = [n * factor for n in case['approach_counts_n_s_e_w']]
        for key, network_key in (('sumo_config', 'net-file'), ('netedit_config', 'sumo-net-file')):
            original = config.PROJECT_DIR / case[key]
            target = destination / original.name
            cfg = ET.parse(original).getroot()
            cfg.find(f'input/{network_key}').set('value', config_path(config.NET_FILE, target.parent))
            cfg.find('input/route-files').set('value', route.name)
            outputs[target] = xml_bytes(cfg)
            case[key] = project_path(target)
    manifest['cases'] = cases
    manifest_path = destination / 'evaluation_cases.json'
    outputs[manifest_path] = (json.dumps(manifest, indent=2) + '\n').encode()
    # Check every existing file before writing; identical generated inputs can be reused.
    for path, data in outputs.items():
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f'Refusing to replace changed evaluation input: {path}')
    destination.mkdir(parents=True, exist_ok=True)
    for path, data in outputs.items():
        if not path.exists():
            path.write_bytes(data)
    return manifest_path


def export_results(output_dir):
    """Export requested three-row table plus all per-case measurements."""
    output_dir = Path(output_dir)
    targets = [output_dir / name for name in ('demand_comparison.csv', 'case_results.csv')]
    if any(p.exists() for p in targets):
        raise FileExistsError('CSV outputs exist; preserve them or choose a new output directory.')
    details, table = [], []
    for demand in DEMANDS:
        directory = output_dir / str(demand)
        settings = json.loads((directory / 'settings.json').read_text())
        if (settings['status'] != 'complete' or settings['split'] != 'evaluation'
                or not settings['q_table_unchanged'] or settings['q_table_sha256_before'] != digest(TABLE_PATH)):
            raise ValueError('Require complete frozen evaluation of the selected 400-episode checkpoint.')
        with (directory / 'runs.csv').open(newline='') as handle:
            runs = list(csv.DictReader(handle))
        if len(runs) != 30:
            raise ValueError('Expected 15 baseline/trained pairs per demand.')
        for case in settings['cases']:
            pair = [r for r in runs if r['case_id'] == case['id']]
            if len(pair) != 2 or {r['controller'] for r in pair} != {'baseline', 'trained'}:
                raise ValueError('Missing or duplicated controller/case results.')
            if any(int(r['seed']) != case['seed'] or int(r['expected_vehicles']) != demand
                   or int(r['elapsed_seconds']) != 3600 for r in pair):
                raise ValueError('Demand, seed, or duration differs from the plan.')
        row = {'traffic_demand_vehicles_per_hour': demand, 'cases_per_controller': 15}
        for metric in METRICS:
            for controller, label in (('baseline', 'baseline'), ('trained', 'q_learning_400')):
                values = [float(r[metric]) for r in runs if r['controller'] == controller]
                row[f'{label}_{metric}'] = max(values) if metric == 'longest_waiting_time' else mean(values)
        table.append(row)
        details.extend({'traffic_demand_vehicles_per_hour': demand,
                        **{k: ('q_learning_400' if k == 'controller' and r[k] == 'trained' else r[k])
                           for k in RUN_FIELDS}} for r in runs)
    for target, rows in zip(targets, (table, details)):
        with target.open('x', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(table, indent=2), flush=True)
    return table


def run(output_dir, prepare_only=False, export_only=False):
    output_dir = Path(output_dir)
    if export_only:
        return export_results(output_dir)
    manifests = [prepare_scaled_manifest(d) for d in DEMANDS]
    # Validate all cases, model provenance and output targets before starting SUMO.
    training = json.loads(TRAINING_SETTINGS.read_text())
    if training['episodes_completed'] != 400 or training['q_table']['sha256'] != digest(TABLE_PATH):
        raise ValueError('Expected the completed, unchanged 400-episode checkpoint.')
    for demand, manifest in zip(DEMANDS, manifests):
        cases, _, _ = load_cases(manifest, 'evaluation', TRAINING_SETTINGS)
        if len(cases) != 15 or any(c['expected_vehicles'] != demand for c in cases):
            raise ValueError('Evaluation inputs do not match the demand plan.')
    if prepare_only:
        print('Prepared and validated all 45 evaluation cases; no simulations run.')
        return
    for demand in DEMANDS:
        if any((output_dir / str(demand) / name).exists()
               for name in ('runs.csv', 'paired.csv', 'settings.json', 'summary.json')):
            raise FileExistsError('Evaluation results exist; choose a new --output-dir.')
    if any((output_dir / name).exists() for name in ('demand_comparison.csv', 'case_results.csv')):
        raise FileExistsError('Comparison CSVs already exist; choose a new --output-dir.')
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'protocol.json').write_text(json.dumps({
        'checkpoint_episodes': 400, 'checkpoint_sha256': digest(TABLE_PATH),
        'demands_vehicles_per_hour': DEMANDS, 'cases_per_demand': 15,
        'planned_simulations': 90, 'learning': False, 'epsilon': 0,
        'baseline': 'always action 0; existing fixed-time timing plan',
        'duration_seconds': 3600, 'warmup_seconds': 0, 'initial_network': 'empty',
        'aggregation': 'Equal-case means for queue, per-vehicle waiting time and completed trips; maximum across all cases for longest waiting time.',
        'waiting_population': 'Departed vehicles, including unfinished trips through cutoff; excludes insertion delay and vehicles never inserted.',
        'traffic': 'Stationary synthetic numbered flows from reserved evaluation files, scaled 1x/2x/4x; same seeds 3000-3014 across levels and controllers.',
        'manifests': {str(d): {'path': str(p), 'sha256': digest(p)} for d, p in zip(DEMANDS, manifests)},
    }, indent=2) + '\n')
    for demand, manifest in zip(DEMANDS, manifests):
        print(f'Evaluating {demand} vehicles/hour: 15 paired cases', flush=True)
        evaluate(split='evaluation', manifest_path=manifest, table_path=TABLE_PATH,
                 training_settings_path=TRAINING_SETTINGS, output_dir=output_dir / str(demand))
    return export_results(output_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=config.RESULTS_DIR / 'evaluation_demand_400')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-only', action='store_true')
    modes.add_argument('--export-only', action='store_true')
    args = parser.parse_args()
    run(args.output_dir, args.prepare_only, args.export_only)

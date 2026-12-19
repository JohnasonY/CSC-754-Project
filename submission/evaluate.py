"""Frozen, paired comparison on validation or reserved final evaluation cases."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import sumolib

from agents.q_learning import QLearningAgent
import config
from environment.environment import SUMOEnvironment

WAIT_FIELDS = ('average_waiting_time', 'average_waiting_time_north',
               'average_waiting_time_south', 'average_waiting_time_east',
               'average_waiting_time_west', 'longest_waiting_time')

RUN_FIELDS = (
    'case_id', 'split', 'scenario', 'seed', 'controller', 'route_file',
    'average_queue', 'episode_reward', 'completed_trips', 'departed',
    'vehicles_in_network', 'pending_vehicles', 'not_departed', 'unfinished_demand',
    'expected_vehicles', 'elapsed_seconds', 'decisions',
    'action_0_count', 'action_1_count', 'action_2_count',
    *WAIT_FIELDS,
)
PAIR_FIELDS = (
    'case_id', 'split', 'scenario', 'seed', 'baseline_average_queue',
    'trained_average_queue', 'queue_difference_trained_minus_baseline',
    'queue_reduction_percent', 'baseline_completed_trips', 'trained_completed_trips',
    'completed_trips_difference', 'baseline_unfinished_demand', 'trained_unfinished_demand',
    *(f'{controller}_{field}' for controller in ('baseline', 'trained') for field in WAIT_FIELDS),
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def demand_signature(path):
    """Ignore XML IDs/formatting; compare actual routes and flow schedules."""
    root = ET.parse(path).getroot()
    routes = {r.attrib['id']: r.attrib['edges'] for r in root.findall('route')}
    flows = []
    for flow in root.findall('flow'):
        attrs = dict(flow.attrib)
        attrs.pop('id', None)
        attrs['route'] = routes[attrs['route']]
        flows.append(tuple(sorted(attrs.items())))
    return tuple(sorted(flows))


def load_cases(manifest_path, split, training_settings_path):
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    training = json.loads(Path(training_settings_path).read_text(encoding='utf-8'))
    if training.get('status') != 'complete':
        raise ValueError('Training settings must describe a completed experiment.')
    if manifest['episode_seconds'] != config.EPISODE_SECONDS:
        raise ValueError('Case duration differs from the environment.')
    if manifest['network_sha256'] != digest(config.NET_FILE):
        raise ValueError('Network changed since the cases were prepared.')
    if training['inputs']['network']['sha256'] != digest(config.NET_FILE):
        raise ValueError('Network differs from training.')
    for key, current in (
        ('episode_seconds', config.EPISODE_SECONDS), ('cycle_seconds', config.CYCLE_SECONDS),
        ('simulation_step_seconds', config.SIMULATION_STEP_SECONDS),
        ('queue_thresholds', list(config.QUEUE_THRESHOLDS)),
        ('timing_plans', {str(k): list(v) for k, v in config.TIMING_PLANS.items()}),
        ('traffic_light_id', config.TRAFFIC_LIGHT_ID),
    ):
        if training[key] != current:
            raise ValueError(f'Environment setting differs from training: {key}')
    training_signatures = {demand_signature(path) for path in config.SCENARIOS.values()}
    # Protect against silently edited training demand when testing separation.
    for name, item in training['inputs']['training_demands'].items():
        if digest(config.SCENARIOS[name]) != item['sha256']:
            raise ValueError(f'Training demand has changed: {name}')
    training_seeds = {case['seed'] for case in training['schedule']}
    identifiers, seeds, signatures = set(), set(), set()
    selected = []
    for case in manifest['cases']:
        if case['split'] not in ('validation', 'evaluation') or case['scenario'] not in config.SCENARIOS:
            raise ValueError('Unknown case split or scenario.')
        if case['id'] in identifiers or case['seed'] in seeds or case['seed'] in training_seeds:
            raise ValueError('Case IDs and seeds must be distinct and separate from training.')
        identifiers.add(case['id'])
        seeds.add(case['seed'])
        if not isinstance(case['seed'], int) or not 0 <= case['seed'] <= 2147483647:
            raise ValueError('SUMO seed must be an integer in 0..2147483647.')
        route = config.PROJECT_DIR / case['route_file']
        if digest(route) != case['route_sha256']:
            raise ValueError(f"Demand hash changed: {case['id']}. Update the manifest deliberately after NETEDIT edits.")
        signature = demand_signature(route)
        if signature in signatures or signature in training_signatures:
            raise ValueError('Demand schedules must differ across cases and from training.')
        signatures.add(signature)
        root = ET.parse(route).getroot()
        flows = root.findall('flow')
        if not flows or root.findall('vehicle') or root.findall('trip'):
            raise ValueError('Case accounting expects explicit numbered flows only.')
        if any('number' not in flow.attrib or float(flow.get('begin', '0')) != 0
               or float(flow.get('end', '0')) != config.EPISODE_SECONDS for flow in flows):
            raise ValueError('Cases must use numbered, stationary flows covering the full episode.')
        if sum(int(flow.attrib['number']) for flow in flows) != case['expected_vehicles']:
            raise ValueError('Manifest demand total differs from route flows.')
        # Configs used for manual SUMO/NETEDIT opening must reference this same input.
        for key, network_option in (('sumo_config', 'net-file'), ('netedit_config', 'sumo-net-file')):
            path = config.PROJECT_DIR / case[key]
            cfg = ET.parse(path).getroot()
            if (path.parent / cfg.find('input/route-files').attrib['value']).resolve() != route.resolve():
                raise ValueError('Config and manifest demand paths differ.')
            if (path.parent / cfg.find(f'input/{network_option}').attrib['value']).resolve() != config.NET_FILE.resolve():
                raise ValueError('Config and manifest networks differ.')
            if key == 'sumo_config':
                if int(cfg.find('random_number/seed').attrib['value']) != case['seed']:
                    raise ValueError('Config and manifest seeds differ.')
                if float(cfg.find('time/end').attrib['value']) != config.EPISODE_SECONDS:
                    raise ValueError('Config and manifest durations differ.')
        if case['split'] == split:
            selected.append(case)
    if not selected:
        raise ValueError(f'No cases found for {split}.')
    return selected, manifest, training


def waiting_metrics(tripinfo_path, route_path, expected_departed):
    """Cumulative stopped time per departed vehicle, including unfinished trips.

    SUMO waitingTime excludes scheduled stops and insertion delay. Vehicles that
    never departed are excluded; zero-wait departed vehicles are included.
    """
    directions = {'N': 'north', 'S': 'south', 'E': 'east', 'W': 'west'}
    flows = {f.get('id'): directions[f.get('route').split('_')[0]]
             for f in ET.parse(route_path).getroot().findall('flow')}
    groups = {direction: [] for direction in directions.values()}
    seen = set()
    for trip in ET.parse(tripinfo_path).getroot().findall('tripinfo'):
        if float(trip.get('depart')) < 0:
            continue
        vehicle_id = trip.get('id')
        flow = vehicle_id.rsplit('.', 1)[0]
        wait = float(trip.get('waitingTime'))
        if vehicle_id in seen or flow not in flows or not np.isfinite(wait) or wait < 0:
            raise ValueError('Invalid or duplicate trip waiting-time record.')
        seen.add(vehicle_id)
        groups[flows[flow]].append(wait)
    values = [value for group in groups.values() for value in group]
    if len(values) != expected_departed:
        raise ValueError('Tripinfo must include every departed vehicle, including unfinished trips.')
    return {
        'average_waiting_time': mean(values) if values else None,
        'longest_waiting_time': max(values) if values else None,
        **{f'average_waiting_time_{direction}': mean(group) if group else None
           for direction, group in groups.items()},
    }


def run_controller(case, controller, agent):
    """Run a fresh empty SUMO episode; never update the agent."""
    env = SUMOEnvironment()
    actions = [0, 0, 0]
    reward_sum = 0.0
    temporary = tempfile.TemporaryDirectory()
    tripinfo_path = Path(temporary.name) / 'tripinfo.xml'
    route_path = config.PROJECT_DIR / case['route_file']
    try:
        state = env.reset(route_path, case['seed'], gui=False, tripinfo_output=tripinfo_path)
        done = False
        while not done:
            action = 0 if controller == 'baseline' else agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)
            reward_sum += reward
            actions[action] += 1
        if info['elapsed_seconds'] != config.EPISODE_SECONDS:
            raise RuntimeError('Evaluation did not run the specified full duration.')
        expected = case['expected_vehicles']
        if not 0 <= info['total_arrived'] <= info['total_departed'] <= expected:
            raise RuntimeError('Invalid demand accounting in the simulation.')
        # SUMO flushes unfinished trip records when the connection closes.
        env.close()
        waits = waiting_metrics(tripinfo_path, route_path, info['total_departed'])
        return {
            'case_id': case['id'], 'split': case['split'], 'scenario': case['scenario'],
            'seed': case['seed'], 'controller': controller, 'route_file': case['route_file'],
            'average_queue': info['episode_average_queue'], 'episode_reward': reward_sum,
            'completed_trips': info['total_arrived'], 'departed': info['total_departed'],
            'vehicles_in_network': info['vehicles_in_network'], 'pending_vehicles': info['pending_vehicles'],
            'not_departed': expected - info['total_departed'],
            'unfinished_demand': expected - info['total_arrived'], 'expected_vehicles': expected,
            'elapsed_seconds': info['elapsed_seconds'], 'decisions': info['decisions'],
            **{f'action_{i}_count': count for i, count in enumerate(actions)},
            **waits,
        }
    finally:
        env.close()
        temporary.cleanup()


def pair_results(case, baseline, trained):
    baseline_queue = baseline['average_queue']
    delta = trained['average_queue'] - baseline_queue
    return {
        'case_id': case['id'], 'split': case['split'], 'scenario': case['scenario'], 'seed': case['seed'],
        'baseline_average_queue': baseline_queue, 'trained_average_queue': trained['average_queue'],
        'queue_difference_trained_minus_baseline': delta,
        'queue_reduction_percent': -100 * delta / baseline_queue if baseline_queue else None,
        'baseline_completed_trips': baseline['completed_trips'],
        'trained_completed_trips': trained['completed_trips'],
        'completed_trips_difference': trained['completed_trips'] - baseline['completed_trips'],
        'baseline_unfinished_demand': baseline['unfinished_demand'],
        'trained_unfinished_demand': trained['unfinished_demand'],
        **{f'{controller}_{field}': row[field]
           for controller, row in (('baseline', baseline), ('trained', trained))
           for field in WAIT_FIELDS},
    }


def summarize(pairs):
    summary = {}
    for scenario in config.SCENARIOS:
        group = [row for row in pairs if row['scenario'] == scenario]
        if not group:
            continue
        differences = [r['queue_difference_trained_minus_baseline'] for r in group]
        reductions = [r['queue_reduction_percent'] for r in group if r['queue_reduction_percent'] is not None]
        summary[scenario] = {
            'paired_cases': len(group),
            'baseline_mean_queue': mean(r['baseline_average_queue'] for r in group),
            'trained_mean_queue': mean(r['trained_average_queue'] for r in group),
            'mean_paired_queue_difference': mean(differences),
            'sample_std_paired_queue_difference': stdev(differences) if len(group) > 1 else None,
            'mean_paired_queue_reduction_percent': mean(reductions) if reductions else None,
            'queue_reduction_range_percent': [min(reductions), max(reductions)] if reductions else None,
            'queue_improved_cases': sum(value < 0 for value in differences),
            'queue_worse_cases': sum(value > 0 for value in differences),
            'queue_tied_cases': sum(value == 0 for value in differences),
            'baseline_mean_completed_trips': mean(r['baseline_completed_trips'] for r in group),
            'trained_mean_completed_trips': mean(r['trained_completed_trips'] for r in group),
            'baseline_mean_unfinished_demand': mean(r['baseline_unfinished_demand'] for r in group),
            'trained_mean_unfinished_demand': mean(r['trained_unfinished_demand'] for r in group),
        }
    return summary


def evaluate(split='validation', manifest_path=config.EVALUATION_CASES_FILE,
             table_path=config.EVALUATION_Q_TABLE_FILE,
             training_settings_path=config.EVALUATION_TRAINING_SETTINGS_FILE, output_dir=None):
    cases, manifest, training = load_cases(manifest_path, split, training_settings_path)
    table_path = Path(table_path)
    table_hash = digest(table_path)
    if table_hash != training['q_table']['sha256']:
        raise ValueError('Model hash differs from the selected training experiment settings.')
    agent = QLearningAgent(seed=0)
    agent.load(table_path)
    agent.epsilon = 0.0
    before = agent.q_table.copy()
    agent.q_table.setflags(write=False)
    binary = sumolib.checkBinary('sumo')
    version = subprocess.run([binary, '--version'], check=True, capture_output=True, text=True).stdout.strip()
    output_dir = Path(output_dir) if output_dir else config.RESULTS_DIR / split
    outputs = [output_dir / name for name in ('runs.csv', 'paired.csv', 'settings.json', 'summary.json')]
    if any(path.exists() for path in outputs):
        raise FileExistsError('Comparison outputs exist. Use a new --output-dir to preserve previous results.')
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        'status': 'running', 'split': split, 'paired_cases_requested': len(cases),
        'paired_cases_completed': 0, 'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'manifest_path': str(Path(manifest_path).resolve()), 'manifest_sha256': digest(manifest_path),
        'q_table_path': str(table_path.resolve()), 'q_table_sha256_before': table_hash,
        'training_settings_sha256': digest(training_settings_path),
        'network_sha256': manifest['network_sha256'], 'cases': cases, 'sumo_version': version,
        'episode_seconds': config.EPISODE_SECONDS, 'cycle_seconds': config.CYCLE_SECONDS,
        'simulation_step_seconds': config.SIMULATION_STEP_SECONDS,
        'queue_thresholds': config.QUEUE_THRESHOLDS, 'timing_plans': config.TIMING_PLANS,
        'initial_conditions': 'empty network; time 0; signal phase 0; observation (0,0,0,0)',
        'gui': False, 'epsilon': 0.0, 'learning': False,
        'baseline_policy': 'always action 0', 'trained_policy': 'argmax Q; lowest-index tie rule',
        'metric_definitions': {
            'average_queue': 'Incoming stopped-vehicle seconds divided by full elapsed episode seconds; same environment as training.',
            'average_waiting_time': 'Mean SUMO tripinfo waitingTime in seconds over all departed vehicles, including unfinished trips and zero-wait vehicles; excludes insertion delay and scheduled stops.',
            'average_waiting_time_by_direction': 'Same per-vehicle waiting-time mean, grouped by original incoming approach N/S/E/W; not current vehicle location.',
            'longest_waiting_time': 'Maximum cumulative SUMO tripinfo waitingTime for any departed vehicle through the episode cutoff, including unfinished trips; seconds.',
            'completed_trips': 'SUMO arrivals during the fixed episode.',
            'not_departed': 'Expected demand minus SUMO departures; includes pending insertion vehicles.',
            'unfinished_demand': 'Expected demand minus completed trips; includes not-departed and unfinished departed demand.',
            'pending_vehicles': 'SUMO vehicles currently waiting for insertion; a subset of not_departed.',
            'queue_difference_trained_minus_baseline': 'Negative favors trained controller.',
            'queue_reduction_percent': '100*(baseline_queue-trained_queue)/baseline_queue; null/blank if baseline is zero.',
        },
        'interpretation': 'Validation may inform tuning. Reserved evaluation is for the fixed final model. Matched seeds control inputs but do not force identical realized trajectories under different actions.',
    }

    def write_settings():
        outputs[2].write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')

    write_settings()
    pairs = []
    try:
        with outputs[0].open('w', newline='', encoding='utf-8') as runs_file, outputs[1].open('w', newline='', encoding='utf-8') as pairs_file:
            run_writer = csv.DictWriter(runs_file, fieldnames=RUN_FIELDS)
            pair_writer = csv.DictWriter(pairs_file, fieldnames=PAIR_FIELDS)
            run_writer.writeheader()
            pair_writer.writeheader()
            for case in cases:
                runs = {}
                for controller in ('baseline', 'trained'):
                    row = run_controller(case, controller, agent)
                    if not np.array_equal(agent.q_table, before) or agent.epsilon != 0:
                        raise RuntimeError('Frozen agent changed during comparison.')
                    if digest(config.PROJECT_DIR / case['route_file']) != case['route_sha256']:
                        raise RuntimeError('Demand changed during paired runs.')
                    runs[controller] = row
                    run_writer.writerow(row)
                    runs_file.flush()
                pair = pair_results(case, runs['baseline'], runs['trained'])
                pairs.append(pair)
                pair_writer.writerow(pair)
                pairs_file.flush()
                settings['paired_cases_completed'] = len(pairs)
                write_settings()
                print(f"Pair {len(pairs)}/{len(cases)} {case['id']} seed={case['seed']} "
                      f"queue: {pair['baseline_average_queue']:.3f} -> {pair['trained_average_queue']:.3f}; "
                      f"completed: {pair['baseline_completed_trips']} -> {pair['trained_completed_trips']}", flush=True)
        after_hash = digest(table_path)
        if after_hash != table_hash or not np.array_equal(agent.q_table, before):
            raise RuntimeError('Saved or in-memory Q-table changed during comparison.')
        settings['q_table_sha256_after'] = after_hash
        settings['q_table_unchanged'] = True
        summary = {'split': split, 'paired_cases': len(pairs), 'scenarios': summarize(pairs),
                   'note': 'Small, predeclared deterministic demand variants; descriptive results do not establish statistical significance or broad generalization.'}
        outputs[3].write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    except BaseException as error:
        settings['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        settings['error'] = f'{type(error).__name__}: {error}'
        write_settings()
        raise
    settings['status'] = 'complete'
    settings['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
    write_settings()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('validation', 'evaluation'), default='validation')
    parser.add_argument('--manifest', type=Path, default=config.EVALUATION_CASES_FILE)
    parser.add_argument('--q-table', type=Path, default=config.EVALUATION_Q_TABLE_FILE)
    parser.add_argument('--training-settings', type=Path, default=config.EVALUATION_TRAINING_SETTINGS_FILE)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--check-only', action='store_true', help='Validate case separation without running SUMO.')
    args = parser.parse_args()
    if args.check_only:
        cases, _, _ = load_cases(args.manifest, args.split, args.training_settings)
        print(f'Validated {len(cases)} {args.split} cases; no simulations were run.')
    else:
        summary = evaluate(args.split, args.manifest, args.q_table, args.training_settings, args.output_dir)
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

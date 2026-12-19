"""Screen stationary demand with fixed timing plans; never load or train an agent."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
from fractions import Fraction
import json
from pathlib import Path
from statistics import mean
import subprocess
from unittest.mock import patch
import xml.etree.ElementTree as ET

import sumolib
import traci

import config
from environment.environment import SUMOEnvironment
from evaluate import digest, waiting_metrics
from prepare_evaluation_cases import xml_bytes


DEMANDS = (3000, 3600)
SEEDS = (4100, 4101, 4102)
DIRECTIONS = SUMOEnvironment.APPROACHES


def scaled_routes(source, demand):
    """Preserve exact per-approach totals; apportion fractional turns locally."""
    root = ET.parse(source).getroot()
    flows = root.findall('flow')
    total = sum(int(f.get('number')) for f in flows)
    for direction in ('N', 'S', 'E', 'W'):
        group = [f for f in flows if f.get('route').startswith(direction + '_')]
        targets = [Fraction(int(f.get('number')) * demand, total) for f in group]
        if sum(targets).denominator != 1:
            raise ValueError('Demand must give integer approach totals.')
        counts = [int(n) for n in targets]
        order = sorted(range(len(group)), key=lambda i: targets[i] - counts[i], reverse=True)
        for i in order[:int(sum(targets)) - sum(counts)]:
            counts[i] += 1
        for flow, count in zip(group, counts):
            flow.set('number', str(count))
    assert sum(int(f.get('number')) for f in flows) == demand
    return xml_bytes(root)


def slope_per_hour(rows, field):
    """Least-squares trend over the final half hour, using full-cycle means."""
    selected = [r for r in rows if r['elapsed_seconds'] > 1800]
    xs = [r['elapsed_seconds'] for r in selected]
    ys = [r[field] for r in selected]
    xbar, ybar = mean(xs), mean(ys)
    return 3600 * sum((x-xbar)*(y-ybar) for x, y in zip(xs, ys)) / sum((x-xbar)**2 for x in xs)


class ScreenEnvironment(SUMOEnvironment):
    def __init__(self):
        super().__init__()
        self.teleport_starts = 0

    def _queues(self):
        queues = super()._queues()
        self.teleport_starts += self._connection.simulation.getStartingTeleportNumber()
        return queues


def run_case(route, demand, scenario, action, seed, output):
    case_id = f'{demand}_{scenario}_plan{action}_seed{seed}'
    tripinfo = output / 'logs' / f'{case_id}.tripinfo.xml'
    warnings = output / 'logs' / f'{case_id}.warnings.log'
    start = traci.start

    def screen_start(command, *args, **kwargs):
        return start([*command, '--time-to-teleport', '-1', '--error-log', str(warnings)], *args, **kwargs)

    env = ScreenEnvironment()
    cycles = []
    try:
        with patch.object(traci, 'start', screen_start):
            env.reset(route, seed, gui=False, tripinfo_output=tripinfo)
        done = False
        while not done:
            state, _, done, info = env.step(action)
            row = {
                'case_id': case_id, 'demand': demand, 'scenario': scenario,
                'action': action, 'seed': seed, 'elapsed_seconds': info['elapsed_seconds'],
                'average_queue': info['average_queue'],
                'departed': info['total_departed'], 'completed_trips': info['total_arrived'],
                'vehicles_in_network': info['vehicles_in_network'],
                'pending_vehicles': info['pending_vehicles'],
                'teleport_starts': env.teleport_starts,
                'state': ''.join(map(str, state)),
                **{f'queue_{d}': q for d, q in zip(DIRECTIONS, info['average_queues'])},
            }
            # Pending insertion plus vehicles already inside is the full backlog.
            row['backlog'] = row['vehicles_in_network'] + row['pending_vehicles']
            cycles.append(row)
        env.close()
        waits = waiting_metrics(tripinfo, route, info['total_departed'])
        quarter2 = mean(r['average_queue'] for r in cycles if 900 < r['elapsed_seconds'] <= 1800)
        quarter4 = mean(r['average_queue'] for r in cycles if r['elapsed_seconds'] > 2700)
        result = {
            'case_id': case_id, 'demand': demand, 'scenario': scenario,
            'action': action, 'seed': seed, 'average_queue': info['episode_average_queue'],
            'completed_trips': info['total_arrived'], 'departed': info['total_departed'],
            'completion_percent': 100 * info['total_arrived'] / demand,
            'unfinished_demand': demand - info['total_arrived'],
            'not_departed': demand - info['total_departed'],
            'vehicles_in_network': info['vehicles_in_network'],
            'pending_vehicles': info['pending_vehicles'],
            'max_pending_at_cycle_end': max(r['pending_vehicles'] for r in cycles),
            'queue_quarter2': quarter2, 'queue_quarter4': quarter4,
            'queue_growth_q4_minus_q2': quarter4 - quarter2,
            'queue_slope_vehicles_per_hour': slope_per_hour(cycles, 'average_queue'),
            'backlog_slope_vehicles_per_hour': slope_per_hour(cycles, 'backlog'),
            'teleport_starts': env.teleport_starts,
            'all_high_state_cycles': sum(r['state'] == '2222' for r in cycles),
            'elapsed_seconds': info['elapsed_seconds'],
            **waits,
        }
        if (len(cycles) != 36 or info['elapsed_seconds'] != 3600
                or not 0 <= result['completed_trips'] <= result['departed'] <= demand
                or result['teleport_starts'] != 0
                or result['unfinished_demand'] != cycles[-1]['backlog']):
            raise RuntimeError(f'Invalid simulation accounting: {case_id}')
        return result, cycles
    finally:
        env.close()


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(runs):
    rows = []
    for demand in DEMANDS:
        for scenario in config.SCENARIOS:
            for action in config.TIMING_PLANS:
                group = [r for r in runs if (r['demand'], r['scenario'], r['action']) == (demand, scenario, action)]
                keys = ('average_queue', 'completed_trips', 'completion_percent', 'unfinished_demand',
                        'not_departed', 'queue_quarter2', 'queue_quarter4',
                        'queue_growth_q4_minus_q2', 'queue_slope_vehicles_per_hour',
                        'backlog_slope_vehicles_per_hour', 'average_waiting_time', 'all_high_state_cycles')
                rows.append({
                    'demand': demand, 'scenario': scenario, 'action': action, 'runs': len(group),
                    **{f'mean_{k}': mean(r[k] for r in group) for k in keys},
                    'worst_not_departed': max(r['not_departed'] for r in group),
                    'worst_queue_growth_q4_minus_q2': max(r['queue_growth_q4_minus_q2'] for r in group),
                    'longest_waiting_time': max(r['longest_waiting_time'] for r in group),
                    'total_teleport_starts': sum(r['teleport_starts'] for r in group),
                })
    return rows


def execute_case(arguments):
    return run_case(*arguments)


def screen(output, workers=4, resume=False):
    if output.exists() and not resume:
        raise FileExistsError('Choose a new output directory to preserve previous results.')
    if workers < 1:
        raise ValueError('Use at least one worker.')
    if config.EPISODE_SECONDS != 3600 or config.CYCLE_SECONDS != 100:
        raise ValueError('Screening requires one-hour episodes and 100-second cycles.')
    binary = sumolib.checkBinary('sumo')
    version = subprocess.run([binary, '--version'], capture_output=True, text=True, check=True).stdout
    protected = [*config.SCENARIOS.values(), config.NET_FILE, *sorted((config.PROJECT_DIR / 'Q-tables').glob('*.npy'))]
    original = {str(p): digest(p) for p in protected}
    output.mkdir(parents=True, exist_ok=resume)
    (output / 'routes').mkdir(exist_ok=resume)
    (output / 'logs').mkdir(exist_ok=resume)
    protocol = {
        'status': 'running', 'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'purpose': 'Demand selection screening only; no Q-table loaded, action selection or learning.',
        'demands': DEMANDS, 'seeds': SEEDS, 'scenario_patterns': list(config.SCENARIOS),
        'timing_plans': config.TIMING_PLANS, 'runs_requested': 54, 'runs_completed': 0,
        'episode_seconds': 3600, 'cycle_seconds': 100, 'step_seconds': 1,
        'initial_conditions': 'Empty network; time 0; phase 0; no warm-up excluded from full-hour metrics.',
        'teleport_recovery': 'Disabled explicitly with --time-to-teleport -1; congestion is retained.',
        'demand_design': 'Original training patterns scaled; exact approach totals; largest-remainder turn rounding per approach (at most one vehicle from ideal). Deterministic planned arrivals; seeds vary SUMO driving behavior only.',
        'queue_metric': 'Stopped incoming vehicles sampled each second, averaged over whole cycles and full hour.',
        'trend_metrics': 'Q4 minus Q2 compares means over 2700-3600 and 900-1800 seconds. Slopes are least-squares over final 18 cycles. Backlog is active network vehicles plus pending insertion.',
        'selection_policy': 'Compare all plans per scenario; prefer demand with a low-backlog, low-growth plan across all patterns and seeds. Descriptive screening, not an exact capacity estimate. A poor fixed plan does not prove overload for all plans.',
        'protected_inputs_before': original, 'sumo_version': version.strip(),
        'script_sha256': digest(__file__), 'route_files': {},
    }
    protocol_path = output / 'protocol.json'
    runs = []
    prior_cycles = []
    if resume:
        previous = json.loads(protocol_path.read_text(encoding='utf-8'))
        if previous['status'] == 'complete' or previous['protected_inputs_before'] != original:
            raise ValueError('Resume requires unfinished screening with unchanged protected inputs.')
        for key in ('demands', 'seeds', 'scenario_patterns', 'timing_plans', 'sumo_version'):
            if previous[key] != json.loads(json.dumps(protocol[key])):
                raise ValueError(f'Resume setting changed: {key}')
        with (output / 'runs.csv').open(newline='', encoding='utf-8') as handle:
            runs = [{k: (v if k in ('case_id', 'scenario') else float(v)) for k, v in row.items()}
                    for row in csv.DictReader(handle)]
        with (output / 'cycles.csv').open(newline='', encoding='utf-8') as handle:
            prior_cycles = list(csv.DictReader(handle))
        if len(prior_cycles) != 36 * len(runs) or len({r['case_id'] for r in runs}) != len(runs):
            raise ValueError('Saved run/cycle accounting is incomplete.')
        for row in runs:
            saved = [r for r in prior_cycles if r['case_id'] == row['case_id']]
            if len(saved) != 36 or [int(r['elapsed_seconds']) for r in saved] != list(range(100, 3601, 100)):
                raise ValueError('Saved cycles do not match completed runs.')
        protocol['started_at_utc'] = previous['started_at_utc']
        protocol['resumed_at_utc'] = datetime.now(timezone.utc).isoformat()
        protocol['previous_script_sha256'] = previous['script_sha256']
        protocol['runs_completed'] = len(runs)
    protocol['workers'] = workers

    def save():
        protocol_path.write_text(json.dumps(protocol, indent=2) + '\n', encoding='utf-8')

    routes = {}
    for demand in DEMANDS:
        for scenario, source in config.SCENARIOS.items():
            route = output / 'routes' / f'{scenario}_{demand}.rou.xml'
            data = scaled_routes(source, demand)
            if route.exists():
                if route.read_bytes() != data:
                    raise ValueError('Saved screening route changed.')
            else:
                route.write_bytes(data)
            routes[demand, scenario] = route
            protocol['route_files'][route.name] = digest(route)
    save()
    completed_ids = {r['case_id'] for r in runs}
    cases = [(route, demand, scenario, action, seed, output)
             for (demand, scenario), route in routes.items()
             for action in config.TIMING_PLANS for seed in SEEDS]
    expected_ids = {f'{demand}_{scenario}_plan{action}_seed{seed}'
                    for _, demand, scenario, action, seed, _ in cases}
    if not completed_ids <= expected_ids:
        raise ValueError('Saved screening contains unknown cases.')
    cases = [case for case in cases
             if f'{case[1]}_{case[2]}_plan{case[3]}_seed{case[4]}' not in completed_ids]
    try:
        mode = 'a' if resume else 'x'
        with ProcessPoolExecutor(max_workers=workers) as pool, (output / 'runs.csv').open(mode, newline='', encoding='utf-8') as run_handle, (output / 'cycles.csv').open(mode, newline='', encoding='utf-8') as cycle_handle:
            run_writer = csv.DictWriter(run_handle, fieldnames=list(runs[0])) if runs else None
            cycle_writer = csv.DictWriter(cycle_handle, fieldnames=list(prior_cycles[0])) if prior_cycles else None
            for row, cycles in pool.map(execute_case, cases):
                if run_writer is None:
                    run_writer = csv.DictWriter(run_handle, fieldnames=list(row))
                    cycle_writer = csv.DictWriter(cycle_handle, fieldnames=list(cycles[0]))
                    run_writer.writeheader()
                    cycle_writer.writeheader()
                run_writer.writerow(row)
                cycle_writer.writerows(cycles)
                run_handle.flush()
                cycle_handle.flush()
                runs.append(row)
                protocol['runs_completed'] = len(runs)
                save()
                print(f"{len(runs)}/54 {row['case_id']} queue={row['average_queue']:.2f} completed={row['completed_trips']} pending={row['not_departed']} queue_growth={row['queue_growth_q4_minus_q2']:.2f}", flush=True)
        write_csv(output / 'summary.csv', summarize(runs))
        after = {str(p): digest(p) for p in protected}
        protocol['protected_inputs_after'] = after
        protocol['protected_inputs_unchanged'] = original == after
        if original != after:
            raise RuntimeError('Protected inputs changed during screening.')
        protocol['status'] = 'complete'
    except BaseException as error:
        protocol.update(status='failed', error=repr(error))
        raise
    finally:
        protocol['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=config.RESULTS_DIR / 'demand_screening_3000_3600')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--resume', action='store_true', help='Continue a stopped screening; never run against an active output directory.')
    args = parser.parse_args()
    screen(args.output_dir.resolve(), args.workers, args.resume)

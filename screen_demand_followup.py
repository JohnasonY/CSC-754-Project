"""Check EW-favored timing with extra seeds after the initial demand screen."""

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json

import config
from evaluate import digest
from screen_demand import execute_case, write_csv


def followup():
    parent = config.RESULTS_DIR / 'demand_screening_3000_3600'
    initial = json.loads((parent / 'protocol.json').read_text(encoding='utf-8'))
    if initial['status'] != 'complete' or not initial['protected_inputs_unchanged']:
        raise ValueError('Require the completed initial screening.')
    output = parent / 'ew_followup'
    output.mkdir()
    (output / 'logs').mkdir()
    seeds = tuple(range(4103, 4108))
    protocol = {
        'status': 'running', 'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'reason': 'EW-favored timing was stable in all initial 3600 seeds but failed in one 3000 seed. Check sensitivity with five additional matched seeds per demand.',
        'demands': [3000, 3600], 'scenario': 'ew_heavy', 'action': 2,
        'seeds': seeds, 'runs_requested': 10, 'runs_completed': 0,
        'initial_protocol_sha256': digest(parent / 'protocol.json'),
        'script_sha256': digest(__file__), 'runner_sha256': digest(config.PROJECT_DIR / 'screen_demand.py'),
        'teleport_recovery': 'Disabled; same one-hour empty-network protocol as the initial screening.',
        'protected_inputs_before': initial['protected_inputs_before'],
    }
    path = output / 'protocol.json'

    def save():
        path.write_text(json.dumps(protocol, indent=2) + '\n', encoding='utf-8')

    save()
    cases = [(parent / 'routes' / f'ew_heavy_{demand}.rou.xml', demand, 'ew_heavy', 2, seed, output)
             for demand in (3000, 3600) for seed in seeds]
    runs, cycles = [], []
    try:
        with ProcessPoolExecutor(max_workers=4) as pool:
            for row, series in pool.map(execute_case, cases):
                runs.append(row)
                cycles.extend(series)
                protocol['runs_completed'] = len(runs)
                save()
                print(f"{len(runs)}/10 {row['case_id']} completed={row['completed_trips']} pending={row['not_departed']} queue_growth={row['queue_growth_q4_minus_q2']:.2f}", flush=True)
        write_csv(output / 'runs.csv', runs)
        write_csv(output / 'cycles.csv', cycles)
        after = {name: digest(name) for name in initial['protected_inputs_before']}
        protocol['protected_inputs_after'] = after
        protocol['protected_inputs_unchanged'] = after == initial['protected_inputs_before']
        if not protocol['protected_inputs_unchanged']:
            raise RuntimeError('Protected inputs changed during follow-up.')
        protocol['status'] = 'complete'
    except BaseException as error:
        protocol.update(status='failed', error=repr(error))
        raise
    finally:
        protocol['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == '__main__':
    followup()

"""Collect medium-demand cycles and compare queue bins offline, without learning."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import sumolib

import config
from evaluate import digest
from screen_demand import execute_case, scaled_routes


SEEDS = (4200, 4201, 4202)
CANDIDATE = (1.5, 3.0, 5.0)


def archive_tripinfo(folder):
    """Keep verifiable raw trip records without large uncompressed artifacts."""
    records = {}
    for source in sorted(folder.glob('*.tripinfo.xml')):
        raw_hash = digest(source)
        target = source.with_suffix(source.suffix + '.gz')
        with source.open('rb') as reader, gzip.open(target, 'xb', compresslevel=6) as writer:
            shutil.copyfileobj(reader, writer)
        with gzip.open(target, 'rb') as reader:
            if hashlib.sha256(reader.read()).hexdigest() != raw_hash:
                raise RuntimeError('Tripinfo archive verification failed.')
        records[target.name] = {'uncompressed_sha256': raw_hash, 'compressed_sha256': digest(target)}
        source.unlink()
    (folder / 'tripinfo_archive_hashes.json').write_text(json.dumps(records, indent=2) + '\n', encoding='utf-8')


def collect(output, workers=4):
    if output.exists():
        raise FileExistsError('Choose a fresh output directory; existing calibration is preserved.')
    if config.EPISODE_SECONDS != 3600 or config.CYCLE_SECONDS != 100 or workers < 1:
        raise ValueError('Require one-hour episodes, 100-second cycles and positive workers.')
    protected = [config.PROJECT_DIR / 'config.py', config.NET_FILE,
                 *config.SCENARIOS.values(), *sorted((config.PROJECT_DIR / 'Q-tables').glob('*.npy'))]
    before = {str(p): digest(p) for p in protected}
    output.mkdir(parents=True)
    (output / 'routes').mkdir()
    (output / 'logs').mkdir()
    protocol = {
        'status': 'running', 'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'purpose': 'Validate candidate state bins offline. No agent or Q-table loaded; no learning or production configuration change.',
        'demand': 2400, 'seeds': SEEDS, 'runs_requested': 27, 'runs_completed': 0,
        'scenarios': list(config.SCENARIOS), 'timing_plans': config.TIMING_PLANS,
        'candidate_thresholds': CANDIDATE, 'active_thresholds_unchanged': config.QUEUE_THRESHOLDS,
        'raw_state_column': 'Uses unchanged active thresholds. Candidate states must be computed from queue_north/south/east/west columns.',
        'episode_seconds': 3600, 'cycle_seconds': 100, 'step_seconds': 1,
        'initial_conditions': 'Empty network, phase 0, time 0; no excluded warm-up for full-hour metrics.',
        'teleport_recovery': 'Automatic jam recovery disabled with --time-to-teleport -1; teleport starts measured each second.',
        'analysis_policy': 'Compare full-hour and post-900-second cycles; include all fixed plans and examine pattern-matched plans separately. Calibration is not a learned-policy performance test.',
        'protected_inputs_before': before, 'routes': {}, 'workers': workers,
        'sumo_version': subprocess.run([sumolib.checkBinary('sumo'), '--version'], capture_output=True, text=True, check=True).stdout.strip(),
        'script_sha256': digest(__file__), 'runner_sha256': digest(config.PROJECT_DIR / 'screen_demand.py'),
    }
    protocol_path = output / 'protocol.json'

    def save():
        protocol_path.write_text(json.dumps(protocol, indent=2) + '\n', encoding='utf-8')

    cases = []
    for scenario, source in config.SCENARIOS.items():
        route = output / 'routes' / f'{scenario}_2400.rou.xml'
        route.write_bytes(scaled_routes(source, 2400))
        protocol['routes'][route.name] = digest(route)
        cases.extend((route, 2400, scenario, action, seed, output)
                     for action in config.TIMING_PLANS for seed in SEEDS)
    save()
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool, (output / 'runs.csv').open('x', newline='', encoding='utf-8') as run_handle, (output / 'cycles.csv').open('x', newline='', encoding='utf-8') as cycle_handle:
            run_writer = cycle_writer = None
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
                protocol['runs_completed'] += 1
                save()
                print(f"{protocol['runs_completed']}/27 {row['case_id']} queue={row['average_queue']:.2f} pending={row['not_departed']} trips={row['completed_trips']}", flush=True)
        archive_tripinfo(output / 'logs')
        after = {str(p): digest(p) for p in protected}
        protocol['protected_inputs_after'] = after
        protocol['protected_inputs_unchanged'] = before == after
        if before != after:
            raise RuntimeError('Protected project inputs changed during calibration.')
        protocol['status'] = 'complete'
    except BaseException as error:
        protocol.update(status='failed', error=repr(error))
        raise
    finally:
        protocol['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=config.RESULTS_DIR / 'threshold_calibration_2400')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    collect(args.output_dir.resolve(), args.workers)

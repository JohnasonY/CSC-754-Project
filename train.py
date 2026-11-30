"""Train one shared Q-table across all three training scenarios, without a GUI."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import sumolib

from agents.q_learning import QLearningAgent
import config
from environment.environment import SUMOEnvironment

FIELDS = (
    'episode', 'scenario', 'seed', 'episode_reward', 'average_queue',
    'epsilon', 'completed_trips', 'decisions', 'elapsed_seconds',
    'departed', 'vehicles_in_network', 'pending_vehicles',
    'expected_vehicles', 'not_departed', 'unfinished_demand',
    'action_0_count', 'action_1_count', 'action_2_count',
)


def make_schedule(episodes, seed, sumo_seed_start):
    """Shuffle balanced blocks and assign a unique, explicit SUMO seed per episode."""
    if episodes < 1 or not 0 <= sumo_seed_start <= 2147483647 - episodes + 1:
        raise ValueError('Use positive episodes and SUMO seeds in 0..2147483647.')
    rng = random.Random(seed)
    schedule = []
    while len(schedule) < episodes:
        block = list(config.SCENARIOS)
        rng.shuffle(block)
        for scenario in block:
            if len(schedule) == episodes:
                break
            schedule.append({'episode': len(schedule) + 1, 'scenario': scenario,
                             'seed': sumo_seed_start + len(schedule)})
    return schedule


def run_episode(env, agent, case):
    """Reset only SUMO; keep the agent's Q-table and exploration RNG alive."""
    epsilon = agent.epsilon
    reward_sum = 0.0
    counts = [0, 0, 0]
    try:
        state = env.reset(config.SCENARIOS[case['scenario']], case['seed'], gui=False)
        done = False
        while not done:
            action = agent.select_action(state, training=True)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            reward_sum += reward
            counts[action] += 1
            state = next_state
        expected = demand_total(config.SCENARIOS[case['scenario']])
        row = {
            **case, 'episode_reward': reward_sum,
            'average_queue': info['episode_average_queue'], 'epsilon': epsilon,
            'completed_trips': info['total_arrived'], 'decisions': info['decisions'],
            'elapsed_seconds': info['elapsed_seconds'], 'departed': info['total_departed'],
            'vehicles_in_network': info['vehicles_in_network'],
            'pending_vehicles': info['pending_vehicles'],
            'expected_vehicles': expected, 'not_departed': expected - info['total_departed'],
            'unfinished_demand': expected - info['total_arrived'],
            **{f'action_{i}_count': count for i, count in enumerate(counts)},
        }
        agent.decay_epsilon()
        return row
    finally:
        env.close()


def file_record(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def demand_total(path):
    """Count the numbered full-episode flows used by this training experiment."""
    flows = ET.parse(path).getroot().findall('flow')
    if not flows or any('number' not in flow.attrib for flow in flows):
        raise ValueError('Training demand accounting requires numbered flows.')
    return sum(int(flow.attrib['number']) for flow in flows)


def load_parent(table_path, settings_path, csv_path, schedule, inputs):
    """Reject mismatched checkpoints before starting SUMO or writing outputs."""
    parent = json.loads(Path(settings_path).read_text(encoding='utf-8'))
    if parent['status'] not in ('complete', 'failed', 'interrupted'):
        raise ValueError('Resume only a completed or stopped experiment, not an active run.')
    completed = parent['episodes_completed']
    if not 0 < completed < len(schedule):
        raise ValueError('--episodes is the total target and must exceed completed episodes.')
    if parent['schedule'][:completed] != schedule[:completed]:
        raise ValueError('Resume scenario schedule or SUMO seeds differ from the parent experiment.')
    if parent['q_table']['sha256'] != file_record(table_path)['sha256']:
        raise ValueError('Resume table does not match its settings hash.')
    for key in ('network', 'training_demands'):
        old = parent['inputs'][key]
        new = inputs[key]
        if key == 'network':
            matches = old['sha256'] == new['sha256']
        else:
            matches = old.keys() == new.keys() and all(old[name]['sha256'] == new[name]['sha256'] for name in new)
        if not matches:
            raise ValueError(f'Resume input differs from training: {key}')
    for key, value in (
        ('learning_rate', config.LEARNING_RATE), ('discount_factor', config.DISCOUNT_FACTOR),
        ('epsilon_min', config.EPSILON_MIN), ('epsilon_decay', config.EPSILON_DECAY),
        ('queue_thresholds', list(config.QUEUE_THRESHOLDS)),
        ('timing_plans', {str(k): list(v) for k, v in config.TIMING_PLANS.items()}),
        ('episode_seconds', config.EPISODE_SECONDS), ('cycle_seconds', config.CYCLE_SECONDS),
        ('simulation_step_seconds', config.SIMULATION_STEP_SECONDS), ('traffic_light_id', config.TRAFFIC_LIGHT_ID),
    ):
        if parent[key] != value:
            raise ValueError(f'Resume setting changed: {key}')
    with Path(csv_path).open(newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != completed:
        raise ValueError('Resume CSV row count differs from the saved checkpoint.')
    for row, case in zip(rows, schedule[:completed]):
        if (int(row['episode']), row['scenario'], int(row['seed'])) != (case['episode'], case['scenario'], case['seed']):
            raise ValueError('Resume CSV and checkpoint schedule differ.')
        expected = demand_total(config.SCENARIOS[row['scenario']])
        row.update(expected_vehicles=expected, not_departed=expected-int(row['departed']),
                   unfinished_demand=expected-int(row['completed_trips']))
    epsilon = parent['epsilon_after_last_episode']
    if not config.EPSILON_MIN <= epsilon <= 1:
        raise ValueError('Invalid saved epsilon.')
    expected_epsilon = parent['epsilon_start']
    for _ in range(completed):
        expected_epsilon = max(config.EPSILON_MIN, expected_epsilon * config.EPSILON_DECAY)
    if not np.isclose(epsilon, expected_epsilon, rtol=1e-12):
        raise ValueError('Saved epsilon does not match the episode count.')
    return parent, rows


def train(episodes=config.TRAINING_EPISODES, seed=config.TRAINING_SEED,
          sumo_seed_start=config.TRAINING_SUMO_SEED_START, output_dir=config.RESULTS_DIR,
          table_path=config.Q_TABLE_FILE, overwrite=False, *, resume_table=None,
          resume_settings=None, resume_csv=None, resume_rng_seed=43):
    schedule = make_schedule(episodes, seed, sumo_seed_start)
    if config.EPISODE_SECONDS % config.CYCLE_SECONDS:
        raise ValueError('Episode duration must be a whole number of signal cycles.')
    inputs = {'network': file_record(config.NET_FILE),
              'training_demands': {name: file_record(path) for name, path in config.SCENARIOS.items()}}
    if config.EVALUATION_CASES_FILE.exists():
        reserved = {case['seed'] for case in json.loads(config.EVALUATION_CASES_FILE.read_text())['cases']}
        if any(case['seed'] in reserved for case in schedule):
            raise ValueError('Training seeds overlap reserved validation/evaluation seeds.')
    resume_args = (resume_table, resume_settings, resume_csv)
    if any(value is not None for value in resume_args) and not all(value is not None for value in resume_args):
        raise ValueError('Resume requires --resume-table, --resume-settings and --resume-csv together.')
    parent, previous_rows = (load_parent(*resume_args, schedule, inputs)
                             if all(value is not None for value in resume_args) else (None, []))
    completed = len(previous_rows)
    binary = sumolib.checkBinary('sumo')
    version = subprocess.run([binary, '--version'], check=True, capture_output=True, text=True).stdout
    output_dir, table_path = Path(output_dir), Path(table_path)
    if table_path.suffix != '.npy':
        raise ValueError('Q-table output must have the .npy extension.')
    csv_path = output_dir / config.TRAINING_CSV.name
    settings_path = output_dir / config.TRAINING_SETTINGS_FILE.name
    if parent:
        sources = {Path(value).resolve() for value in resume_args}
        if any(path.resolve() in sources for path in (csv_path, settings_path, table_path)):
            raise ValueError('Resume must use separate output paths to preserve its parent experiment.')
    if not overwrite and any(p.exists() for p in (csv_path, settings_path, table_path)):
        raise FileExistsError('Training outputs exist. Choose new output paths or use --overwrite.')
    output_dir.mkdir(parents=True, exist_ok=True)
    agent = QLearningAgent(seed=resume_rng_seed if parent else seed)
    if parent:
        agent.load(resume_table)
        agent.epsilon = parent['epsilon_after_last_episode']
        if 'agent_rng_state' in parent:
            agent.rng.bit_generator.state = parent['agent_rng_state']
    rng_mode = ('restored' if 'agent_rng_state' in parent else 'reseeded_legacy') if parent else 'fresh'
    env = SUMOEnvironment()
    settings = {
        'status': 'running', 'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'episodes_requested': episodes, 'episodes_completed': completed,
        'episodes_previously_completed': completed, 'additional_episodes_requested': episodes-completed,
        'agent_seed': (parent['agent_seed'] if rng_mode == 'restored' else resume_rng_seed) if parent else seed,
        'scenario_seed': seed, 'rng_resume_mode': rng_mode,
        'scenario_selection': 'seeded shuffled blocks of all three scenarios',
        'schedule': schedule, 'inputs': inputs, 'gui': False,
        'episode_seconds': config.EPISODE_SECONDS, 'cycle_seconds': config.CYCLE_SECONDS,
        'simulation_step_seconds': config.SIMULATION_STEP_SECONDS,
        'learning_rate': agent.alpha, 'discount_factor': agent.gamma,
        'epsilon_start': parent['epsilon_start'] if parent else agent.epsilon,
        'continuation_epsilon_start': agent.epsilon, 'epsilon_min': config.EPSILON_MIN,
        'epsilon_decay': config.EPSILON_DECAY, 'queue_thresholds': config.QUEUE_THRESHOLDS,
        'timing_plans': config.TIMING_PLANS, 'traffic_light_id': config.TRAFFIC_LIGHT_ID,
        'initial_state': [0, 0, 0, 0], 'initial_conditions': 'empty network; phase 0; time 0',
        'q_table_shape': list(agent.q_table.shape), 'q_table_path': str(table_path.resolve()),
        'python_version': sys.version, 'numpy_version': np.__version__, 'sumo_version': version.strip(),
        'metrics': {
            'episode_reward': 'sum of negative mean total stopped incoming vehicles per cycle',
            'average_queue': 'incoming queue vehicle-seconds divided by elapsed episode seconds',
            'completed_trips': 'sum of SUMO arrived vehicles during the episode',
            'epsilon': 'exploration probability used during this episode, before decay',
            'unfinished_demand': 'numbered flow demand minus completed trips at episode end',
            'not_departed': 'numbered flow demand minus departed vehicles; includes pending insertion',
        },
        'evaluation_separation': 'Training inputs only. Deterministic arrivals require separate held-out demand variants; new seeds alone are insufficient.',
        'checkpoint_note': 'Q-values, epsilon and exploration RNG are checkpointed. Legacy 200-episode checkpoints lack RNG state; that continuation is explicitly reseeded, not an exact uninterrupted replay.',
    }
    if parent:
        settings['parent_checkpoint'] = {
            'table': file_record(resume_table), 'settings': file_record(resume_settings),
            'csv': file_record(resume_csv), 'episodes_completed': completed,
        }

    def save_settings():
        temporary = settings_path.with_suffix('.tmp.json')
        temporary.write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
        temporary.replace(settings_path)

    def save_checkpoint():
        temporary = table_path.with_suffix('.tmp.npy')
        agent.save(temporary)
        temporary.replace(table_path)
        settings['q_table'] = file_record(table_path)
        settings['agent_rng_state'] = agent.rng.bit_generator.state
        settings['epsilon_after_last_episode'] = agent.epsilon

    save_settings()
    try:
        with csv_path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(previous_rows)
            handle.flush()
            save_checkpoint()
            save_settings()
            for case in schedule[completed:]:
                row = run_episode(env, agent, case)
                writer.writerow(row)
                handle.flush()
                save_checkpoint()
                settings['episodes_completed'] = case['episode']
                settings['epsilon_after_last_episode'] = agent.epsilon
                save_settings()
                print(f"Episode {case['episode']}/{episodes} {case['scenario']} seed={case['seed']} "
                      f"reward={row['episode_reward']:.2f} queue={row['average_queue']:.3f} "
                      f"epsilon={row['epsilon']:.4f} trips={row['completed_trips']}", flush=True)
    except BaseException as error:
        settings['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        settings['error'] = f'{type(error).__name__}: {error}'
        save_settings()
        raise
    settings['status'] = 'complete'
    settings['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
    settings['q_table'] = file_record(table_path)
    save_settings()
    return csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=config.TRAINING_EPISODES,
                        help='Total target episodes, including any resumed history.')
    parser.add_argument('--seed', type=int, default=config.TRAINING_SEED)
    parser.add_argument('--sumo-seed-start', type=int, default=config.TRAINING_SUMO_SEED_START)
    parser.add_argument('--output-dir', type=Path, default=config.RESULTS_DIR)
    parser.add_argument('--q-table', type=Path, default=config.Q_TABLE_FILE)
    parser.add_argument('--overwrite', action='store_true', help='Replace outputs with a fresh run.')
    parser.add_argument('--resume-table', type=Path)
    parser.add_argument('--resume-settings', type=Path)
    parser.add_argument('--resume-csv', type=Path)
    parser.add_argument('--resume-rng-seed', type=int, default=43,
                        help='Exploration seed used only when a legacy checkpoint lacks RNG state.')
    args = parser.parse_args()
    train(args.episodes, args.seed, args.sumo_seed_start, args.output_dir, args.q_table, args.overwrite,
          resume_table=args.resume_table, resume_settings=args.resume_settings,
          resume_csv=args.resume_csv, resume_rng_seed=args.resume_rng_seed)


if __name__ == '__main__':
    main()

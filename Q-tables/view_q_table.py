"""Display the saved Q-table without changing it or starting SUMO."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np


DEFAULT_TABLE = Path(__file__).resolve().parent / 'q_table.npy'
ACTION_NAMES = ('Balanced', 'N/S priority', 'E/W priority')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--table', type=Path, default=DEFAULT_TABLE,
                        help='Table to inspect; defaults to q_table.npy beside this script.')
    args = parser.parse_args()
    try:
        table = np.load(args.table, allow_pickle=False).astype(float)
        if table.shape != (81, 3) or not np.isfinite(table).all():
            raise ValueError('Expected a finite numeric Q-table with shape (81, 3).')
    except (OSError, ValueError, TypeError) as error:
        parser.error(f'Cannot read Q-table: {error}')

    print(f'Table: {args.table.resolve()}')
    print(f'Shape: {table.shape[0]} states x {table.shape[1]} actions')
    print('State order: north, south, east, west. Categories: 0=low, 1=medium, 2=high.')
    print('Actions: 0=Balanced, 1=N/S priority, 2=E/W priority.')
    print('Q-values estimate future cumulative reward, not just one-cycle reward.')
    print('Greedy action = highest Q-value (closest to zero when all are negative).')
    print('Ties select the lowest action index, matching the agent.')
    print()
    header = f"{'Row':>3}  {'N S E W':7}  {'Q(0)':>12}  {'Q(1)':>12}  {'Q(2)':>12}  Greedy action"
    print(header)
    print('-' * 96)
    for index, state in enumerate(product(range(3), repeat=4)):
        values = table[index]
        action = int(np.argmax(values))
        state_text = ' '.join(str(category) for category in state)
        value_text = '  '.join(f'{value:12.4f}' for value in values)
        note = ' [all zero]' if np.all(values == 0) else ''
        print(f'{index:3d}  {state_text}  {value_text}  {action}: {ACTION_NAMES[action]}{note}')
    print()
    nonzero_rows = int(np.count_nonzero(np.any(table != 0, axis=1)))
    print(f'Rows with at least one nonzero Q-value: {nonzero_rows}/81')
    print('Zero values may be untouched initial values; they do not prove zero queue.')
    print('An all-zero row selects action 0 by the tie rule, not by learned preference.')


if __name__ == '__main__':
    main()

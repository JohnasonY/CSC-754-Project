"""Plot training diagnostics only; these are not held-out evaluation results."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import config


ACTION_NAMES = ('Balanced', 'N/S priority', 'E/W priority')


def plot_training(csv_path=config.TRAINING_CSV, output_dir=config.TRAINING_PLOTS_DIR, window=10):
    if window < 1:
        raise ValueError('Moving-average window must be positive.')
    with Path(csv_path).open(newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError('No completed training episodes found.')
    settings_path = Path(csv_path).parent / config.TRAINING_SETTINGS_FILE.name
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    continuation_episode = settings.get('episodes_previously_completed', 0)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    grouped = {name: [r for r in rows if r['scenario'] == name] for name in config.SCENARIOS}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for name, cases in grouped.items():
        if not cases:
            continue
        episodes = [int(r['episode']) for r in cases]
        for ax, field in zip(axes[0], ('episode_reward', 'average_queue')):
            values = [float(r[field]) for r in cases]
            smooth = [mean(values[max(0, i-window+1):i+1]) for i in range(len(values))]
            line, = ax.plot(episodes, smooth, label=name)
            ax.scatter(episodes, values, s=9, alpha=0.2, color=line.get_color())
    axes[0, 0].set(title='Episode reward (higher is better)', ylabel='Sum of cycle rewards')
    axes[0, 1].set(title='Mean total incoming queue (lower is better)', ylabel='Stopped vehicles')
    for ax in axes[0]:
        ax.set_xlabel('Global training episode')
        ax.legend()
        ax.grid(alpha=0.2)
    episodes = [int(r['episode']) for r in rows]
    axes[1, 0].plot(episodes, [float(r['epsilon']) for r in rows])
    axes[1, 0].set(title='Exploration used during each episode', xlabel='Episode', ylabel='Epsilon')
    actions = np.array([[int(r[f'action_{i}_count']) for r in rows] for i in range(3)], dtype=float)
    totals = actions.sum(axis=0)
    shares = actions / totals
    smooth = np.array([[mean(v[max(0, j-window+1):j+1]) for j in range(len(v))] for v in shares])
    axes[1, 1].stackplot(episodes, smooth, labels=ACTION_NAMES, alpha=0.8)
    axes[1, 1].set(title=f'Action shares ({window}-episode moving mean)', xlabel='Episode', ylabel='Share', ylim=(0, 1))
    axes[1, 1].legend(loc='upper right')
    title = f'Training diagnostics; scenario curves use up to {window} same-scenario episodes'
    if continuation_episode:
        for ax in axes.flat:
            ax.axvline(continuation_episode + 0.5, color='black', linestyle=':', linewidth=1)
        title += f'\nDotted line: continuation after episode {continuation_episode}; RNG mode: {settings.get("rng_resume_mode", "unknown")}'
    fig.suptitle(title, fontsize=12)
    fig.savefig(output_dir / 'learning_curves.png', dpi=160, bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    summary = {}
    x = np.arange(len(grouped))
    for i, label in enumerate(ACTION_NAMES):
        frequencies = []
        for cases in grouped.values():
            total = sum(int(r['decisions']) for r in cases)
            frequencies.append(sum(int(r[f'action_{i}_count']) for r in cases) / total if total else 0)
        ax.bar(x + (i-1)*0.25, frequencies, width=0.25, label=label)
    ax.set(xticks=x, xticklabels=list(grouped), ylabel='Fraction of training decisions',
           title='Action frequencies include exploratory actions', ylim=(0, 1))
    ax.legend()
    fig.savefig(output_dir / 'action_frequencies.png', dpi=160, bbox_inches='tight')
    plt.close(fig)
    for name, cases in grouped.items():
        if not cases:
            continue
        size = min(window, len(cases) // 2) if len(cases) > 1 else 1
        total = sum(int(r['decisions']) for r in cases)
        summary[name] = {
            'episodes': len(cases), 'comparison_window': size,
            'first_mean_queue': mean(float(r['average_queue']) for r in cases[:size]),
            'last_mean_queue': mean(float(r['average_queue']) for r in cases[-size:]),
            'first_mean_reward': mean(float(r['episode_reward']) for r in cases[:size]),
            'last_mean_reward': mean(float(r['episode_reward']) for r in cases[-size:]),
            'action_counts': [sum(int(r[f'action_{i}_count']) for r in cases) for i in range(3)],
            'action_shares': [sum(int(r[f'action_{i}_count']) for r in cases)/total for i in range(3)],
        }
    report = {'episodes': len(rows), 'continuation_episode': continuation_episode, 'scenarios': summary,
              'interpretation': 'Descriptive training diagnostics with exploration and changing policy. No baseline comparison or held-out improvement claim.'}
    (output_dir / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=config.TRAINING_CSV)
    parser.add_argument('--output-dir', type=Path, default=config.TRAINING_PLOTS_DIR)
    parser.add_argument('--window', type=int, default=10)
    args = parser.parse_args()
    plot_training(args.csv, args.output_dir, args.window)


if __name__ == '__main__':
    main()

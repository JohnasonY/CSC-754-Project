"""Show matched baseline/trained results, including individual paired cases."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import config


def plot_results(directory):
    directory = Path(directory)
    with (directory / 'paired.csv').open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError('No completed paired results.')
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), sharey='row', constrained_layout=True)
    for column, scenario in enumerate(config.SCENARIOS):
        group = [r for r in rows if r['scenario'] == scenario]
        for row in group:
            axes[0, column].plot([0, 1], [float(row['baseline_average_queue']), float(row['trained_average_queue'])],
                                 marker='o', alpha=0.7, label=row['case_id'].rsplit('_', 1)[-1])
            axes[1, column].plot([0, 1], [int(row['baseline_completed_trips']), int(row['trained_completed_trips'])],
                                 marker='o', alpha=0.7)
        for ax in axes[:, column]:
            ax.set_xticks([0, 1], ['Baseline', 'Trained'])
            ax.grid(axis='y', alpha=0.2)
            ax.set_xlim(-0.2, 1.2)
        if group:
            axes[0, column].plot([0, 1], [mean(float(r['baseline_average_queue']) for r in group),
                                         mean(float(r['trained_average_queue']) for r in group)],
                                 color='black', linestyle='--', linewidth=2, label='Mean')
        axes[0, column].set_title(scenario)
        axes[0, column].legend(title='Case', fontsize=8)
        axes[1, column].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 0].set_ylabel('Mean total stopped incoming vehicles\n(lower is better)')
    axes[1, 0].set_ylabel('Completed trips in 3600 s\n(higher is better)')
    fig.suptitle(f"{rows[0]['split'].capitalize()} comparison: each line joins a matched demand/seed pair")
    path = directory / 'paired_comparison.png'
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(path.resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=config.RESULTS_DIR / 'validation')
    plot_results(parser.parse_args().results_dir)

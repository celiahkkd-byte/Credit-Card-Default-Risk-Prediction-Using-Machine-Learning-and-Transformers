"""
Loss Function Experiment (Phase 2.2)
Compare BCE vs Weighted BCE on B1-2 baseline.
Generates results in results/2.2loss/.

Usage: poetry run python run_loss.py
"""

from pathlib import Path

from experiment_utils import (
    BASE_CONFIG, STANDARD_COLUMNS,
    train_single, write_epoch_history,
    write_results_csv,
)
from experiment_summary import build_summary
from visualisation import refresh_loss

OUTPUT_DIR = Path('results/2.2loss')
PREFIX = 'loss'

SETTINGS = [
    ('BCE', {'use_weighted_bce': False, 'experiment_note': 'bce'}),
    ('Weighted BCE', {'use_weighted_bce': True, 'experiment_note': 'weighted_bce'}),
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels, results, histories = [], [], []

    for label, overrides in SETTINGS:
        print(f'\n{"="*50}')
        print(f'Training: {label}')
        print(f'{"="*50}')

        cfg = {**BASE_CONFIG, 'experiment_group': 'loss', **overrides}
        r, h = train_single(cfg)
        labels.append(label)
        results.append(r)
        histories.append(h)

        # History file name: bce or weighted_bce
        hist_name = overrides['experiment_note']
        write_epoch_history(OUTPUT_DIR / f'{hist_name}_history.csv', h)

    # ---- Summary CSV ----
    write_results_csv(
        OUTPUT_DIR / f'{PREFIX}_results.csv',
        labels, results, 'Setting', STANDARD_COLUMNS,
    )

    refresh_loss()
    build_summary(OUTPUT_DIR, OUTPUT_DIR / f'{PREFIX}_results.csv')

    print(f'\nAll results saved to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()

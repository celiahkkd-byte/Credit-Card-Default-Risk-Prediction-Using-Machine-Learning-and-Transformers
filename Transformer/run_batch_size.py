"""
Batch Size Experiment (Phase 2.4)
Compare batch_size = 32, 64, 128 on B1-2 baseline.
Generates results in results/2.4batch_size/.

Usage: poetry run python run_batch_size.py
"""

from pathlib import Path

from experiment_utils import (
    BASE_CONFIG, STANDARD_COLUMNS,
    train_single, write_epoch_history,
    write_results_csv,
)
from experiment_summary import build_summary
from visualisation import refresh_batch_size

OUTPUT_DIR = Path('results/2.4batch_size')
PREFIX = 'batch_size'

SETTINGS = [
    ('32',  {'batch_size': 32,  'experiment_note': 'batch_size=32'}),
    ('64',  {'batch_size': 64,  'experiment_note': 'batch_size=64'}),
    ('128', {'batch_size': 128, 'experiment_note': 'batch_size=128'}),
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels, results, histories = [], [], []

    for label, overrides in SETTINGS:
        print(f'\n{"="*50}')
        print(f'Training: batch_size = {label}')
        print(f'{"="*50}')

        cfg = {**BASE_CONFIG, 'experiment_group': 'batch_size', **overrides}
        r, h = train_single(cfg)
        labels.append(label)
        results.append(r)
        histories.append(h)
        write_epoch_history(OUTPUT_DIR / f'batch_size={label}_history.csv', h)

    # ---- Summary CSV ----
    write_results_csv(
        OUTPUT_DIR / f'{PREFIX}_results.csv',
        labels, results, 'Setting', STANDARD_COLUMNS,
    )

    refresh_batch_size()
    build_summary(OUTPUT_DIR, OUTPUT_DIR / f'{PREFIX}_results.csv')

    print(f'\nAll results saved to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()

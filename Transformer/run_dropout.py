"""
Dropout Experiment (Phase 2.3)
Compare dropout = 0.0, 0.1, 0.3 on B1-2 baseline.
Generates results in results/2.3dropout/.

Usage: poetry run python run_dropout.py
"""

from pathlib import Path

from experiment_utils import (
    BASE_CONFIG, STANDARD_COLUMNS,
    train_single, write_epoch_history,
    write_results_csv,
)
from experiment_summary import build_summary
from visualisation import refresh_dropout

OUTPUT_DIR = Path('results/2.3dropout')
PREFIX = 'dropout'

SETTINGS = [
    ('0.0', {'dropout': 0.0, 'experiment_note': 'dropout=0.0'}),
    ('0.1', {'dropout': 0.1, 'experiment_note': 'dropout=0.1'}),
    ('0.3', {'dropout': 0.3, 'experiment_note': 'dropout=0.3'}),
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels, results, histories = [], [], []

    for label, overrides in SETTINGS:
        print(f'\n{"="*50}')
        print(f'Training: dropout = {label}')
        print(f'{"="*50}')

        cfg = {**BASE_CONFIG, 'experiment_group': 'dropout', **overrides}
        r, h = train_single(cfg)
        labels.append(label)
        results.append(r)
        histories.append(h)
        write_epoch_history(OUTPUT_DIR / f'dropout={label}_history.csv', h)

    # ---- Summary CSV ----
    write_results_csv(
        OUTPUT_DIR / f'{PREFIX}_results.csv',
        labels, results, 'Setting', STANDARD_COLUMNS,
    )

    refresh_dropout()
    build_summary(OUTPUT_DIR, OUTPUT_DIR / f'{PREFIX}_results.csv')

    print(f'\nAll results saved to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()

"""
Patience Sensitivity Experiment
Compare patience = 5, 7, 10, 15 on B1-2 baseline.
Generates results in results/2.5patience/.

Usage: poetry run python run_patience.py
"""

from pathlib import Path

from experiment_utils import (
    BASE_CONFIG, STANDARD_COLUMNS,
    train_single, write_epoch_history,
    write_results_csv,
)
from experiment_summary import build_summary
from visualisation import refresh_patience

OUTPUT_DIR = Path('results/2.5patience')
PREFIX = 'patience'

SETTINGS = [
    ('5',  {'patience': 5,  'experiment_note': 'patience=5'}),
    ('7',  {'patience': 7,  'experiment_note': 'patience=7'}),
    ('10', {'patience': 10, 'experiment_note': 'patience=10'}),
    ('15', {'patience': 15, 'experiment_note': 'patience=15'}),
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels, results, histories = [], [], []

    for label, overrides in SETTINGS:
        print(f'\n{"="*50}')
        print(f'Training: patience = {label}')
        print(f'{"="*50}')

        cfg = {**BASE_CONFIG, 'experiment_group': 'patience', **overrides}
        r, h = train_single(cfg)
        labels.append(label)
        results.append(r)
        histories.append(h)
        write_epoch_history(OUTPUT_DIR / f'patience={label}_history.csv', h)

    # ---- Summary CSV ----
    write_results_csv(
        OUTPUT_DIR / f'{PREFIX}_results.csv',
        labels, results, 'Setting', STANDARD_COLUMNS,
    )

    refresh_patience()
    build_summary(OUTPUT_DIR, OUTPUT_DIR / f'{PREFIX}_results.csv')

    print(f'\nAll results saved to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()

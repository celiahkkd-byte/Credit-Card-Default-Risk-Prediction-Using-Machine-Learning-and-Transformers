"""
Learning Rate Experiment (Phase 2.1)
Compare lr = 1e-2, 1e-3, 1e-4 on B1-2 baseline.
Generates results in results/2.1lr/.

Usage: poetry run python run_lr.py
"""

from pathlib import Path

from experiment_utils import (
    BASE_CONFIG, STANDARD_COLUMNS,
    train_single, write_epoch_history,
    write_results_csv,
)
from experiment_summary import build_summary
from visualisation import refresh_lr

OUTPUT_DIR = Path('results/2.1lr')
PREFIX = 'lr'

SETTINGS = [
    ('1e-2',  {'lr': 1e-2,  'experiment_note': 'lr=1e-2'}),
    ('5e-3',  {'lr': 5e-3,  'experiment_note': 'lr=5e-3'}),
    ('1e-3',  {'lr': 1e-3,  'experiment_note': 'lr=1e-3'}),
    ('5e-4',  {'lr': 5e-4,  'experiment_note': 'lr=5e-4'}),
    ('1e-4',  {'lr': 1e-4,  'experiment_note': 'lr=1e-4'}),
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels, results, histories = [], [], []

    for label, overrides in SETTINGS:
        print(f'\n{"="*50}')
        print(f'Training: lr = {label}')
        print(f'{"="*50}')

        cfg = {**BASE_CONFIG, 'experiment_group': 'lr', **overrides}
        r, h = train_single(cfg)
        labels.append(label)
        results.append(r)
        histories.append(h)
        write_epoch_history(OUTPUT_DIR / f'lr={label}_history.csv', h)

    # ---- Summary CSV ----
    write_results_csv(
        OUTPUT_DIR / f'{PREFIX}_results.csv',
        labels, results, 'Setting', STANDARD_COLUMNS,
    )

    refresh_lr()
    build_summary(OUTPUT_DIR, OUTPUT_DIR / f'{PREFIX}_results.csv')

    print(f'\nAll results saved to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()

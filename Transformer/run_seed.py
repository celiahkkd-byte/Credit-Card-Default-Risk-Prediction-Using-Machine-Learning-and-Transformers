"""
Seed Stability Experiment (Phase 3)
Compare seed = 42, 123, 999 on B1-2 to assess training stability.
Generates results in results/3seed/.

Usage: poetry run python run_seed.py
"""

import numpy as np
from pathlib import Path

from experiment_utils import (
    BASE_CONFIG, SEED_COLUMNS,
    train_single, write_epoch_history,
    write_results_csv,
)
from experiment_summary import build_summary
from visualisation import refresh_seed

OUTPUT_DIR = Path('results/3seed')
PREFIX = 'seed'

SETTINGS = [
    ('42',  {'seed': 42,  'experiment_note': 'seed=42'}),
    ('123', {'seed': 123, 'experiment_note': 'seed=123'}),
    ('999', {'seed': 999, 'experiment_note': 'seed=999'}),
]

SUMMARY_METRICS = [
    ('best_val_auc', 'Best Validation AUC'),
    ('best_val_f1', 'Best Validation F1'),
    ('test_auc', 'Test AUC'),
    ('test_f1', 'Test F1'),
    ('test_accuracy', 'Accuracy'),
    ('test_precision', 'Precision'),
    ('test_recall', 'Recall'),
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels, results, histories = [], [], []

    for label, overrides in SETTINGS:
        print(f'\n{"="*50}')
        print(f'Training: seed = {label}')
        print(f'{"="*50}')

        cfg = {**BASE_CONFIG, 'experiment_group': 'seed', **overrides}
        r, h = train_single(cfg)
        labels.append(label)
        results.append(r)
        histories.append(h)
        write_epoch_history(OUTPUT_DIR / f'seed={label}_history.csv', h)

    # ---- Summary CSV ----
    write_results_csv(
        OUTPUT_DIR / f'{PREFIX}_results.csv',
        labels, results, 'Setting', SEED_COLUMNS,
    )

    refresh_seed()
    build_summary(OUTPUT_DIR, OUTPUT_DIR / f'{PREFIX}_results.csv')

    print(f'\nAll results saved to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()

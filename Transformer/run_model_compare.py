"""
Model Comparison Experiment (Phase 4)
Compare B1-1, B1-2, B1-3, B1-4, B1-5, B1-6 with fixed training configuration.
Generates results in results/4model_compare/.

Usage: poetry run python run_model_compare.py
"""

from pathlib import Path

from experiment_utils import (
    BASE_CONFIG, MODEL_COLUMNS,
    train_single, write_epoch_history,
    write_results_csv,
)
from experiment_summary import build_summary
from visualisation import refresh_model_compare

OUTPUT_DIR = Path('results/4model_compare')
PREFIX = 'model_compare'

SETTINGS = [
    ('B1-1', {'variant': 'B1-1', 'experiment_note': 'B1-1'}),
    ('B1-2', {'variant': 'B1-2', 'experiment_note': 'B1-2'}),
    ('B1-3', {'variant': 'B1-3', 'experiment_note': 'B1-3'}),
    ('B1-4', {'variant': 'B1-4', 'experiment_note': 'B1-4'}),
    ('B1-5', {'variant': 'B1-5', 'experiment_note': 'B1-5'}),
    ('B1-6', {'variant': 'B1-6', 'experiment_note': 'B1-6'}),
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels, results, histories = [], [], []

    for label, overrides in SETTINGS:
        print(f'\n{"="*50}')
        print(f'Training: {label}')
        print(f'{"="*50}')

        cfg = {**BASE_CONFIG, 'experiment_group': 'model_compare', **overrides}
        r, h = train_single(cfg)
        labels.append(label)
        results.append(r)
        histories.append(h)
        write_epoch_history(OUTPUT_DIR / f'{label}_history.csv', h)

    # ---- Summary CSV ----
    write_results_csv(
        OUTPUT_DIR / f'{PREFIX}_results.csv',
        labels, results, 'Model', MODEL_COLUMNS,
    )

    refresh_model_compare()
    build_summary(OUTPUT_DIR, OUTPUT_DIR / f'{PREFIX}_results.csv')

    print(f'\nAll results saved to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()

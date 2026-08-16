"""
visualisation.py
Batch generate/refresh all bar and line charts in the results directory from CSV files, without retraining.

Usage: poetry run python visualisation.py
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def read_labels(df):
    return df.iloc[:, 0].astype(str).tolist()


def pretty_label(prefix, label):
    if prefix == 'lr':
        try:
            value = float(label)
            return f'{value:.0e}'.replace('e-0', 'e-').replace('e+0', 'e+')
        except ValueError:
            return label
    return label


def find_history_file(directory, prefix, label):
    exact = directory / f'{prefix}={label}_history.csv'
    if exact.exists():
        return exact

    candidates = sorted(directory.glob(f'{prefix}=*_history.csv'))
    label_num = None
    try:
        label_num = float(label)
    except ValueError:
        label_num = None

    for path in candidates:
        value_text = path.name[len(prefix) + 1:-12]
        if value_text == label:
            return path
        if label_num is not None:
            try:
                if np.isclose(float(value_text), label_num):
                    return path
            except ValueError:
                pass

    raise FileNotFoundError(f'No history file matched {prefix}={label} in {directory}')


def plot_bar_chart(labels, values, title, xlabel, ylabel, save_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = [f'C{i}' for i in range(len(labels))]
    bars = ax.bar(range(len(labels)), values, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    values = np.asarray(values, dtype=float)
    min_v = float(values.min())
    max_v = float(values.max())
    value_range = max_v - min_v

    if value_range == 0:
        padding = 0.01 if max_v <= 1 else max(abs(max_v) * 0.02, 0.01)
    else:
        padding = max(value_range * 0.35, 0.002 if max_v <= 1 else value_range * 0.1)

    y_start = min_v - padding
    y_end = max_v + padding

    if min_v >= 0 and max_v <= 1.05:
        y_start = max(0, y_start)
        y_end = min(1.0, y_end) if max_v <= 1 else y_end

    ax.set_ylim(y_start, y_end)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + padding * 0.15,
            f'{val:.4f}',
            ha='center',
            va='bottom'
        )
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Chart: {Path(save_path).name}')


def plot_curve(histories, labels, y_col, title, ylabel, save_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    all_values = []
    for i, (hist, label) in enumerate(zip(histories, labels)):
        df = pd.DataFrame(hist)
        ax.plot(df['epoch'], df[y_col], marker='o', markersize=4, color=f'C{i}', label=label)
        all_values.extend(df[y_col].tolist())
    ax.set_xlabel('Epoch')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    if all_values:
        values = np.asarray(all_values, dtype=float)
        min_v = float(values.min())
        max_v = float(values.max())
        value_range = max_v - min_v
        padding = max(value_range * 0.1, 0.002 if max_v <= 1 else 0.01)
        y_start = min_v - padding
        y_end = max_v + padding
        if min_v >= 0 and max_v <= 1.05:
            y_start = max(0, y_start)
            y_end = min(1.0, y_end) if max_v <= 1 else y_end
        ax.set_ylim(y_start, y_end)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Chart: {Path(save_path).name}')


def refresh_lr():
    d = Path('results/2.1lr')
    df = pd.read_csv(d / 'lr_results.csv')
    raw_labels = read_labels(df)
    labels = [pretty_label('lr', l) for l in raw_labels]
    histories = [pd.read_csv(find_history_file(d, 'lr', l)).to_dict('records') for l in raw_labels]
    plot_bar_chart(labels, df['Best Validation AUC'], 'Learning Rate vs Best Validation AUC', 'Learning Rate', 'Best Validation AUC', d / 'lr_best_val_auc_bar.png')
    plot_bar_chart(labels, df['Best Validation F1'], 'Learning Rate vs Best Validation F1', 'Learning Rate', 'Best Validation F1', d / 'lr_best_val_f1_bar.png')
    plot_curve(histories, labels, 'val_auc', 'Validation AUC vs Epoch for Learning Rate Experiment', 'Validation AUC', d / 'lr_val_auc_curve.png')


def refresh_loss():
    d = Path('results/2.2loss')
    df = pd.read_csv(d / 'loss_results.csv')
    labels = read_labels(df)
    plot_bar_chart(labels, df['Best Validation AUC'], 'Loss Function vs Best Validation AUC', 'Loss Function', 'Best Validation AUC', d / 'loss_best_val_auc_bar.png')
    plot_bar_chart(labels, df['Best Validation F1'], 'Loss Function vs Best Validation F1', 'Loss Function', 'Best Validation F1', d / 'loss_best_val_f1_bar.png')


def refresh_dropout():
    d = Path('results/2.3dropout')
    df = pd.read_csv(d / 'dropout_results.csv')
    labels = read_labels(df)
    histories = [pd.read_csv(find_history_file(d, 'dropout', l)).to_dict('records') for l in labels]
    plot_bar_chart(labels, df['Best Validation AUC'], 'Dropout vs Best Validation AUC', 'Dropout', 'Best Validation AUC', d / 'dropout_best_val_auc_bar.png')
    plot_bar_chart(labels, df['Best Validation F1'], 'Dropout vs Best Validation F1', 'Dropout', 'Best Validation F1', d / 'dropout_best_val_f1_bar.png')
    plot_curve(histories, labels, 'train_loss', 'Training Loss vs Epoch for Dropout Experiment', 'Training Loss', d / 'dropout_train_loss_curve.png')
    plot_curve(histories, labels, 'val_loss', 'Validation Loss vs Epoch for Dropout Experiment', 'Validation Loss', d / 'dropout_val_loss_curve.png')


def refresh_batch_size():
    d = Path('results/2.4batch_size')
    df = pd.read_csv(d / 'batch_size_results.csv')
    labels = read_labels(df)
    histories = [pd.read_csv(find_history_file(d, 'batch_size', l)).to_dict('records') for l in labels]
    plot_bar_chart(labels, df['Best Validation AUC'], 'Batch Size vs Best Validation AUC', 'Batch Size', 'Best Validation AUC', d / 'batch_size_best_val_auc_bar.png')
    plot_bar_chart(labels, df['Best Validation F1'], 'Batch Size vs Best Validation F1', 'Batch Size', 'Best Validation F1', d / 'batch_size_best_val_f1_bar.png')
    plot_curve(histories, labels, 'val_auc', 'Validation AUC vs Epoch for Batch Size Experiment', 'Validation AUC', d / 'batch_size_val_auc_curve.png')


def refresh_seed():
    d = Path('results/3seed')
    df = pd.read_csv(d / 'seed_results.csv')
    labels = read_labels(df)
    plot_bar_chart(labels, df['Test AUC'], 'Seed Stability: Test AUC', 'Seed', 'Test AUC', d / 'seed_test_auc_bar.png')
    plot_bar_chart(labels, df['Test F1'], 'Seed Stability: Test F1', 'Seed', 'Test F1', d / 'seed_test_f1_bar.png')


def refresh_model_compare():
    d = Path('results/4model_compare')
    df = pd.read_csv(d / 'model_compare_results.csv')
    labels = read_labels(df)
    histories = []
    for l in labels:
        f = d / f'{l}_history.csv'
        if f.exists():
            histories.append(pd.read_csv(f).to_dict('records'))
        else:
            histories.append([])
    plot_curve(histories, labels, 'val_auc', 'Validation AUC vs Epoch for Model Comparison', 'Validation AUC', d / 'model_compare_val_auc_curve.png')
    plot_bar_chart(labels, df['Best Validation AUC'], 'Model Compare: Best Validation AUC', 'Model Variant', 'Best Validation AUC', d / 'model_compare_val_auc_bar.png')
    plot_bar_chart(labels, df['Best Validation F1'], 'Model Compare: Best Validation F1', 'Model Variant', 'Best Validation F1', d / 'model_compare_val_f1_bar.png')
    plot_bar_chart(labels, df['Test AUC'], 'Model Compare: Test AUC', 'Model Variant', 'Test AUC', d / 'model_compare_test_auc_bar.png')
    plot_bar_chart(labels, df['Test F1'], 'Model Compare: Test F1', 'Model Variant', 'Test F1', d / 'model_compare_test_f1_bar.png')


def refresh_patience():
    d = Path('results/2.5patience')
    df = pd.read_csv(d / 'patience_results.csv')
    labels = read_labels(df)
    histories = [pd.read_csv(find_history_file(d, 'patience', l)).to_dict('records') for l in labels]
    plot_bar_chart(labels, df['Best Validation AUC'], 'Patience vs Best Validation AUC', 'Patience', 'Best Validation AUC', d / 'patience_best_val_auc_bar.png')
    plot_bar_chart(labels, df['Best Validation F1'], 'Patience vs Best Validation F1', 'Patience', 'Best Validation F1', d / 'patience_best_val_f1_bar.png')
    plot_curve(histories, labels, 'val_auc', 'Validation AUC vs Epoch for Patience Experiment', 'Validation AUC', d / 'patience_val_auc_curve.png')


def main():
    print('Refreshing all experiment charts from CSV...')
    refresh_lr()
    refresh_loss()
    refresh_dropout()
    refresh_batch_size()
    refresh_seed()
    refresh_model_compare()
    refresh_patience()
    print('All charts refreshed.')


if __name__ == '__main__':
    main()

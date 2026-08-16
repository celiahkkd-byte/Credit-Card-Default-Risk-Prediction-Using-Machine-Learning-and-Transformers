"""
Shared utilities for experiment scripts.

Provides:
- BASE_CONFIG: default training configuration (Phase 2 baseline on B1-2)
- train_single(cfg): run one training experiment, return results + history
- plot_bar_chart / plot_curve: chart generation
- write_results_csv / format_md_table: summary output helpers
"""

import matplotlib
matplotlib.use('Agg')

import csv
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data_preprocessing import (
    load_and_split_data, TokenizerSchemeOne, CreditCardDataset,
    CATEGORICAL_COLS, CONTINUOUS_COLS,
)
from model import build_model
from train import (
    set_seed, build_criterion, build_optimizer,
    train_one_epoch, evaluate, append_experiment_result,
    write_epoch_history,
)


# ======================== Default Config ========================
# Phase 2 baseline: B1-2 with default hyperparameters

BASE_CONFIG = {
    'data_path': 'cleaned_credit_card_data.csv',
    'seed': 42,
    'variant': 'B1-2',
    'd_model': 64,
    'num_heads': 4,
    'd_ff': 128,
    'num_layers_override': None,
    'dropout': 0.1,
    'batch_size': 64,
    'lr': 5e-4,
    'weight_decay': 1e-5,
    'epochs': 50,
    'patience': 10,
    'use_weighted_bce': True,
    'optimizer': 'adamw',
}


# ======================== Column Definitions ========================

STANDARD_COLUMNS = [
    ('best_val_auc', 'Best Validation AUC'),
    ('best_val_f1', 'Best Validation F1'),
    ('test_auc', 'Test AUC'),
    ('test_f1', 'Test F1'),
    ('test_accuracy', 'Accuracy'),
    ('test_precision', 'Precision'),
    ('test_recall', 'Recall'),
    ('best_epoch', 'Best Epoch'),
    ('stopping_epoch', 'Stopping Epoch'),
    ('total_training_time_sec', 'Total Time (s)'),
]

SEED_COLUMNS = [
    ('best_val_auc', 'Best Validation AUC'),
    ('best_val_f1', 'Best Validation F1'),
    ('test_auc', 'Test AUC'),
    ('test_f1', 'Test F1'),
    ('test_accuracy', 'Accuracy'),
    ('test_precision', 'Precision'),
    ('test_recall', 'Recall'),
    ('best_epoch', 'Best Epoch'),
    ('stopping_epoch', 'Stopping Epoch'),
    ('avg_epoch_time_sec', 'Avg Epoch Time (s)'),
    ('total_training_time_sec', 'Total Time (s)'),
    ('run_timestamp', 'Run Timestamp'),
]

MODEL_COLUMNS = [
    ('best_val_auc', 'Best Validation AUC'),
    ('best_val_f1', 'Best Validation F1'),
    ('test_auc', 'Test AUC'),
    ('test_f1', 'Test F1'),
    ('test_accuracy', 'Accuracy'),
    ('test_precision', 'Precision'),
    ('test_recall', 'Recall'),
    ('best_epoch', 'Best Epoch'),
    ('stopping_epoch', 'Stopping Epoch'),
    ('total_training_time_sec', 'Total Time (s)'),
    ('run_timestamp', 'Run Timestamp'),
]


# ======================== Training ========================

def train_single(cfg):
    """
    Run a single training experiment.

    Args:
        cfg: config dict with all training parameters,
             plus 'experiment_group' and 'experiment_note'.
    Returns:
        results: dict with summary metrics
        history: list of dicts, one per epoch
    """
    set_seed(cfg['seed'])
    run_timestamp = datetime.now().isoformat(timespec='seconds')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    total_start = time.perf_counter()

    # ---- Data ----
    X_tr, X_va, X_te, y_tr, y_va, y_te = load_and_split_data(cfg['data_path'])
    tok = TokenizerSchemeOne()
    tok.fit(X_tr)

    train_ds = CreditCardDataset(tok.transform(X_tr), y_tr)
    val_ds = CreditCardDataset(tok.transform(X_va), y_va)
    test_ds = CreditCardDataset(tok.transform(X_te), y_te)

    gen = torch.Generator()
    gen.manual_seed(cfg['seed'])

    train_loader = DataLoader(
        train_ds, batch_size=cfg['batch_size'], shuffle=True, generator=gen,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg['batch_size'])
    test_loader = DataLoader(test_ds, batch_size=cfg['batch_size'])

    # ---- Model ----
    model = build_model(
        variant=cfg['variant'],
        vocab_sizes=tok.vocab_sizes,
        num_cont=len(CONTINUOUS_COLS),
        d_model=cfg['d_model'],
        num_heads=cfg['num_heads'],
        d_ff=cfg['d_ff'],
        dropout=cfg['dropout'],
        num_layers_override=cfg.get('num_layers_override'),
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  Parameters: {num_params:,}')

    # ---- Training ----
    criterion = build_criterion(y_tr, device, cfg['use_weighted_bce'])
    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg['epochs'],
    )

    best_val_auc = float('-inf')
    best_val_f1 = float('-inf')
    best_epoch = 0
    stopping_epoch = cfg['epochs']
    patience_counter = 0
    best_state = None
    epoch_times = []
    history = []

    for epoch in range(1, cfg['epochs'] + 1):
        t0 = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
        )
        val_m = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        dt = time.perf_counter() - t0
        epoch_times.append(dt)

        history.append({
            'epoch': epoch,
            'train_loss': round(train_loss, 6),
            'train_acc': round(train_acc, 6),
            'val_loss': round(val_m['loss'], 6),
            'val_acc': round(val_m['acc'], 6),
            'val_precision': round(val_m['precision'], 6),
            'val_recall': round(val_m['recall'], 6),
            'val_f1': round(val_m['f1'], 6),
            'val_auc': round(val_m['auc'], 6),
            'epoch_time_sec': round(dt, 4),
        })

        print(
            f"  Epoch {epoch:3d}/{cfg['epochs']} | "
            f"Loss: {train_loss:.4f} | "
            f"Val AUC: {val_m['auc']:.4f}, F1: {val_m['f1']:.4f} | "
            f"{dt:.1f}s"
        )

        if val_m['auc'] > best_val_auc:
            best_val_auc = val_m['auc']
            best_val_f1 = val_m['f1']
            best_epoch = epoch
            patience_counter = 0
            best_state = {
                k: v.cpu().clone() for k, v in model.state_dict().items()
            }
        else:
            patience_counter += 1
            if patience_counter >= cfg['patience']:
                stopping_epoch = epoch
                print(f'  Early stopping at epoch {epoch}')
                break
    else:
        stopping_epoch = cfg['epochs']

    # ---- Test ----
    model.load_state_dict(best_state)
    model.to(device)
    test_m = evaluate(model, test_loader, criterion, device)
    total_time = time.perf_counter() - total_start
    avg_epoch_time = sum(epoch_times) / len(epoch_times) if epoch_times else 0

    results = {
        'best_val_auc': round(best_val_auc, 6),
        'best_val_f1': round(best_val_f1, 6),
        'test_auc': round(test_m['auc'], 6),
        'test_f1': round(test_m['f1'], 6),
        'test_accuracy': round(test_m['acc'], 6),
        'test_precision': round(test_m['precision'], 6),
        'test_recall': round(test_m['recall'], 6),
        'best_epoch': best_epoch,
        'stopping_epoch': stopping_epoch,
        'avg_epoch_time_sec': round(avg_epoch_time, 4),
        'total_training_time_sec': round(total_time, 4),
        'run_timestamp': run_timestamp,
        'num_params': num_params,
    }

    print(
        f'  -> Test AUC: {results["test_auc"]:.6f}, '
        f'F1: {results["test_f1"]:.6f}'
    )

    # Append to master experiment log
    row = {
        'run_timestamp': run_timestamp,
        'experiment_group': cfg.get('experiment_group', ''),
        'experiment_note': cfg.get('experiment_note', ''),
        'variant': cfg['variant'],
        'seed': cfg['seed'],
        'd_model': cfg['d_model'],
        'num_heads': cfg['num_heads'],
        'd_ff': cfg['d_ff'],
        'num_layers_override': cfg.get('num_layers_override'),
        'cont_projection': model.cont_projection,
        'dropout': cfg['dropout'],
        'batch_size': cfg['batch_size'],
        'lr': cfg['lr'],
        'weight_decay': cfg['weight_decay'],
        'epochs': cfg['epochs'],
        'patience': cfg['patience'],
        'use_weighted_bce': cfg['use_weighted_bce'],
        'optimizer': cfg['optimizer'],
        'num_params': num_params,
        'best_val_auc': results['best_val_auc'],
        'best_val_f1': results['best_val_f1'],
        'best_epoch': best_epoch,
        'stopping_epoch': stopping_epoch,
        'test_accuracy': results['test_accuracy'],
        'test_precision': results['test_precision'],
        'test_recall': results['test_recall'],
        'test_f1': results['test_f1'],
        'test_auc': results['test_auc'],
        'avg_epoch_time_sec': results['avg_epoch_time_sec'],
        'total_training_time_sec': results['total_training_time_sec'],
    }
    append_experiment_result('experiment_results.csv', row)

    return results, history


# ======================== Charts ========================

def plot_bar_chart(labels, values, title, xlabel, ylabel, save_path):
    """Generate a bar chart with value annotations."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = [f'C{i}' for i in range(len(labels))]
    bars = ax.bar(range(len(labels)), values, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    min_v = min(values)
    max_v = max(values)
    if max_v - min_v < 0.2:  
        y_start = max(0, min_v - 0.02)
        y_end = max_v + 0.02
        ax.set_ylim(y_start, y_end)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(),
            f'{val:.4f}', ha='center', va='bottom',
        )
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Chart: {Path(save_path).name}')


def plot_curve(histories, labels, y_col, title, ylabel, save_path):
    """Generate a multi-line curve chart with markers."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (hist, label) in enumerate(zip(histories, labels)):
        df = pd.DataFrame(hist)
        ax.plot(
            df['epoch'], df[y_col],
            marker='o', markersize=4, color=f'C{i}', label=label,
        )
    ax.set_xlabel('Epoch')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Chart: {Path(save_path).name}')


# ======================== CSV / Markdown ========================

def write_results_csv(path, labels, results_list, first_col, columns):
    """Write a summary CSV with one row per setting."""
    fieldnames = [first_col] + [display for _, display in columns]
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for label, res in zip(labels, results_list):
            row = {first_col: label}
            for key, display in columns:
                row[display] = res.get(key, '')
            writer.writerow(row)
    print(f'  CSV: {Path(path).name}')


def format_md_table(labels, results_list, first_col, columns):
    """Format results as a Markdown table string."""
    headers = [first_col] + [display for _, display in columns]
    lines = ['| ' + ' | '.join(headers) + ' |']
    seps = ['---'] + ['---:'] * len(columns)
    lines.append('| ' + ' | '.join(seps) + ' |')
    for label, res in zip(labels, results_list):
        vals = [str(label)]
        for key, _ in columns:
            vals.append(str(res.get(key, '')))
        lines.append('| ' + ' | '.join(vals) + ' |')
    return '\n'.join(lines)

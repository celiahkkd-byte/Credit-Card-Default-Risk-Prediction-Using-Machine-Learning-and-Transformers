"""
Scheme 1: Training and Evaluation Script
Supports training, validation and testing for B1-1 / B1-2 / B1-3 / B1-4 / B1-5 / B1-6 variants.
"""

import csv
from datetime import datetime
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import numpy as np

from data_preprocessing import (
    load_and_split_data, TokenizerSchemeOne, CreditCardDataset,
    CATEGORICAL_COLS, CONTINUOUS_COLS
)
from model import build_model


# ======================== Config ========================
CONFIG = {
    'data_path': 'cleaned_credit_card_data.csv',
    'seed': 42,
    'experiment_group': 'best_model',   # e.g. baseline / lr / dropout / loss / seed
    'experiment_note': 'b1-4_seed42',

    # Model
    'variant': 'B1-4',       # 'B1-1', 'B1-2', 'B1-3', 'B1-4', 'B1-5', 'B1-6'
    'd_model': 64,
    'num_heads': 4,
    'd_ff': 128,
    'num_layers_override': None,
    'dropout': 0.1,

    # Training
    'batch_size': 128,
    'lr': 5e-4,
    'weight_decay': 1e-5,
    'epochs': 50,
    'patience': 10,           # early stopping patience
    'use_weighted_bce': True,
    'optimizer': 'adamw',    # 'adam' or 'adamw'
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_criterion(y_train, device, use_weighted_bce):
    if use_weighted_bce:
        num_pos = y_train.sum()
        num_neg = len(y_train) - num_pos
        pos_weight = torch.tensor([num_neg / num_pos], dtype=torch.float32).to(device)
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    return nn.BCEWithLogitsLoss()


def build_optimizer(model, cfg):
    optimizer_name = cfg['optimizer'].lower()
    if optimizer_name == 'adamw':
        return torch.optim.AdamW(
            model.parameters(),
            lr=cfg['lr'],
            weight_decay=cfg['weight_decay'],
        )
    if optimizer_name == 'adam':
        return torch.optim.Adam(
            model.parameters(),
            lr=cfg['lr'],
            weight_decay=cfg['weight_decay'],
        )

    raise ValueError(f"Unknown optimizer: {cfg['optimizer']}. Choose from ['adam', 'adamw']")


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for batch_x, batch_y in loader:
        x_cat = batch_x['cat'].to(device)
        x_cont = batch_x['cont'].to(device)
        y = batch_y.to(device)

        optimizer.zero_grad()
        logits = model(x_cat, x_cont)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        preds = (torch.sigmoid(logits) >= 0.5).long().cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(y.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_probs, all_labels = [], [], []

    for batch_x, batch_y in loader:
        x_cat = batch_x['cat'].to(device)
        x_cont = batch_x['cont'].to(device)
        y = batch_y.to(device)

        logits = model(x_cat, x_cont)
        loss = criterion(logits, y)

        total_loss += loss.item() * y.size(0)
        probs = torch.sigmoid(logits).cpu().numpy()
        preds = (probs >= 0.5).astype(int)
        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(y.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs)
    return {
        'loss': avg_loss,
        'acc': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'y_true': np.array(all_labels),
        'y_pred': np.array(all_preds),
    }


def append_experiment_result(csv_path, row):
    csv_file = Path(csv_path)
    fieldnames = list(row.keys())

    if not csv_file.exists():
        with csv_file.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(row)
        return

    with csv_file.open('r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        existing_fieldnames = reader.fieldnames or []
        existing_rows = list(reader)

    if existing_fieldnames == fieldnames:
        with csv_file.open('a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(row)
        return

    merged_fieldnames = existing_fieldnames[:]
    for name in fieldnames:
        if name not in merged_fieldnames:
            merged_fieldnames.append(name)

    normalized_existing_rows = []
    for existing_row in existing_rows:
        normalized_existing_rows.append({
            key: existing_row.get(key, '')
            for key in merged_fieldnames
        })

    normalized_new_row = {key: row.get(key, '') for key in merged_fieldnames}

    with csv_file.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=merged_fieldnames)
        writer.writeheader()
        writer.writerows(normalized_existing_rows)
        writer.writerow(normalized_new_row)


def write_epoch_history(csv_path, rows):
    csv_file = Path(csv_path)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []

    with csv_file.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    cfg = CONFIG
    set_seed(cfg['seed'])
    run_timestamp = datetime.now().isoformat(timespec='seconds')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Run Timestamp: {run_timestamp}")
    print(f"Model variant: {cfg['variant']}")
    print(f"Seed: {cfg['seed']}")
    print(f"Experiment Group: {cfg['experiment_group']}")
    print(f"Experiment Note: {cfg['experiment_note']}")
    print(f"Loss: {'weighted_bce' if cfg['use_weighted_bce'] else 'bce'}")
    print(f"Optimizer: {cfg['optimizer']}")
    total_start_time = time.perf_counter()

    # ---- 1. Data ----
    print("\n[1/4] Loading and splitting data...")
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data(cfg['data_path'])

    tokenizer = TokenizerSchemeOne()
    tokenizer.fit(X_train)

    X_train_tok = tokenizer.transform(X_train)
    X_val_tok = tokenizer.transform(X_val)
    X_test_tok = tokenizer.transform(X_test)

    train_ds = CreditCardDataset(X_train_tok, y_train)
    val_ds = CreditCardDataset(X_val_tok, y_val)
    test_ds = CreditCardDataset(X_test_tok, y_test)

    train_generator = torch.Generator()
    train_generator.manual_seed(cfg['seed'])

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg['batch_size'],
        shuffle=True,
        generator=train_generator,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg['batch_size'])
    test_loader = DataLoader(test_ds, batch_size=cfg['batch_size'])

    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    # ---- 2. Model ----
    print("\n[2/4] Building model...")
    model = build_model(
        variant=cfg['variant'],
        vocab_sizes=tokenizer.vocab_sizes,
        num_cont=len(CONTINUOUS_COLS),
        d_model=cfg['d_model'],
        num_heads=cfg['num_heads'],
        d_ff=cfg['d_ff'],
        dropout=cfg['dropout'],
        num_layers_override=cfg['num_layers_override'],
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {num_params:,}")

    # ---- 3. Training ----
    print("\n[3/4] Training...")
    criterion = build_criterion(y_train, device, cfg['use_weighted_bce'])
    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'])

    best_val_auc = float('-inf')
    best_val_f1 = float('-inf')
    best_epoch = 0
    stopping_epoch = cfg['epochs']
    patience_counter = 0
    best_state = None
    epoch_times = []
    epoch_history = []

    for epoch in range(1, cfg['epochs'] + 1):
        epoch_start_time = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        epoch_time = time.perf_counter() - epoch_start_time
        epoch_times.append(epoch_time)

        print(f"  Epoch {epoch:3d}/{cfg['epochs']} | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
              f"Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['acc']:.4f}, "
              f"Precision: {val_metrics['precision']:.4f}, Recall: {val_metrics['recall']:.4f}, "
              f"F1: {val_metrics['f1']:.4f}, AUC: {val_metrics['auc']:.4f} | "
              f"Time: {epoch_time:.2f}s")

        epoch_history.append({
            'epoch': epoch,
            'train_loss': round(train_loss, 6),
            'train_acc': round(train_acc, 6),
            'val_loss': round(val_metrics['loss'], 6),
            'val_acc': round(val_metrics['acc'], 6),
            'val_precision': round(val_metrics['precision'], 6),
            'val_recall': round(val_metrics['recall'], 6),
            'val_f1': round(val_metrics['f1'], 6),
            'val_auc': round(val_metrics['auc'], 6),
            'epoch_time_sec': round(epoch_time, 4),
        })

        # Early stopping based on validation AUC
        if val_metrics['auc'] > best_val_auc:
            best_val_auc = val_metrics['auc']
            best_val_f1 = val_metrics['f1']
            best_epoch = epoch
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= cfg['patience']:
                stopping_epoch = epoch
                print(f"  Early stopping at epoch {epoch} (best val AUC: {best_val_auc:.4f})")
                break
    else:
        stopping_epoch = cfg['epochs']

    # ---- 4. Test ----
    print("\n[4/4] Evaluating on test set...")
    model.load_state_dict(best_state)
    model.to(device)

    test_metrics = evaluate(model, test_loader, criterion, device)
    total_training_time = time.perf_counter() - total_start_time
    avg_epoch_time = sum(epoch_times) / len(epoch_times) if epoch_times else 0.0

    print(f"\n{'='*50}")
    print(f"  Test Results ({cfg['variant']})")
    print(f"{'='*50}")
    print(f"  Accuracy       : {test_metrics['acc']:.4f}")
    print(f"  Precision      : {test_metrics['precision']:.4f}")
    print(f"  Recall         : {test_metrics['recall']:.4f}")
    print(f"  F1 Score       : {test_metrics['f1']:.4f}")
    print(f"  AUC-ROC        : {test_metrics['auc']:.4f}")
    print(f"  Best Val AUC   : {best_val_auc:.4f}")
    print(f"  Best Val F1    : {best_val_f1:.4f}")
    print(f"  Best Epoch     : {best_epoch}")
    print(f"  Stopping Epoch : {stopping_epoch}")
    print(f"  Avg Epoch Time : {avg_epoch_time:.2f}s")
    print(f"  Total Time     : {total_training_time:.2f}s")
    print(f"\n  Classification Report:")
    print(classification_report(
        test_metrics['y_true'],
        test_metrics['y_pred'],
        target_names=['Non-default', 'Default'],
    ))

    # Save model
    torch.save({
        'model_state': best_state,
        'config': cfg,
        'vocab_sizes': tokenizer.vocab_sizes,
        'num_params': num_params,
        'best_val_auc': best_val_auc,
        'best_val_f1': best_val_f1,
        'best_epoch': best_epoch,
        'stopping_epoch': stopping_epoch,
        'avg_epoch_time_sec': avg_epoch_time,
        'total_training_time_sec': total_training_time,
        'test_metrics': {
            'accuracy': test_metrics['acc'],
            'precision': test_metrics['precision'],
            'recall': test_metrics['recall'],
            'f1': test_metrics['f1'],
            'auc': test_metrics['auc'],
        },
    }, f"best_model_{cfg['variant']}.pt")
    print(f"  Model saved to best_model_{cfg['variant']}.pt")

    history_path = Path('results') / cfg['experiment_group'] / f"{cfg['experiment_note']}_history.csv"
    write_epoch_history(history_path, epoch_history)
    print(f"  Epoch history saved to {history_path}")

    experiment_row = {
        'run_timestamp': run_timestamp,
        'experiment_group': cfg['experiment_group'],
        'experiment_note': cfg['experiment_note'],
        'variant': cfg['variant'],
        'seed': cfg['seed'],
        'd_model': cfg['d_model'],
        'num_heads': cfg['num_heads'],
        'd_ff': cfg['d_ff'],
        'num_layers_override': cfg['num_layers_override'],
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
        'best_val_auc': round(best_val_auc, 6),
        'best_val_f1': round(best_val_f1, 6),
        'best_epoch': best_epoch,
        'stopping_epoch': stopping_epoch,
        'test_accuracy': round(test_metrics['acc'], 6),
        'test_precision': round(test_metrics['precision'], 6),
        'test_recall': round(test_metrics['recall'], 6),
        'test_f1': round(test_metrics['f1'], 6),
        'test_auc': round(test_metrics['auc'], 6),
        'avg_epoch_time_sec': round(avg_epoch_time, 4),
        'total_training_time_sec': round(total_training_time, 4),
    }
    append_experiment_result('experiment_results.csv', experiment_row)
    print("  Experiment result appended to experiment_results.csv")




if __name__ == '__main__':
    main()

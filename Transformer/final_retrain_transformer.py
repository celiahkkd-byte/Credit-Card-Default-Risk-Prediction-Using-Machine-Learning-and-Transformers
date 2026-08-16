import csv
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data_preprocessing import (
    load_and_split_data,
    TokenizerSchemeOne,
    CreditCardDataset,
    CATEGORICAL_COLS,
    CONTINUOUS_COLS,
)
from model import build_model
from train import set_seed, build_criterion, build_optimizer, train_one_epoch, evaluate


CONFIG = {
    # Data
    'data_path': 'cleaned_credit_card_data.csv',
    'seed': 42,

    # Final selected architecture / hyperparameters
    'variant': 'B1-4',
    'd_model': 64,
    'num_heads': 4,
    'd_ff': 128,
    'num_layers_override': None,
    'dropout': 0.1,
    'batch_size': 128,
    'lr': 5e-4,
    'weight_decay': 1e-5,
    'use_weighted_bce': True,
    'optimizer': 'adamw',

    # IMPORTANT:
    # Set this to the best epoch (or median best epoch across seeds)
    # determined during the validation-based model-selection stage.
    'final_epochs': 12,

    # Output
    'experiment_group': 'final_retrain_transformer',
    'experiment_note': 'B1-4_trainval85_fixed_epoch',
}


RESULT_COLUMNS = [
    'run_timestamp',
    'experiment_group',
    'experiment_note',
    'variant',
    'seed',
    'train_size',
    'test_size',
    'd_model',
    'num_heads',
    'd_ff',
    'num_layers_override',
    'dropout',
    'batch_size',
    'lr',
    'weight_decay',
    'optimizer',
    'use_weighted_bce',
    'final_epochs',
    'test_loss',
    'test_accuracy',
    'test_precision',
    'test_recall',
    'test_f1',
    'test_auc',
    'avg_epoch_time_sec',
    'total_training_time_sec',
    'model_path',
]


def write_results_csv(csv_path: Path, row: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists()
    with csv_path.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, '') for k in RESULT_COLUMNS})


def save_attention_profile(model, dataset, device, cfg, output_dir: Path) -> None:
    """
    Save the report-style Figure 12 attention profile for the final model.
    """
    if not getattr(model, 'use_cls', False):
        print("Attention profile skipped: model does not use a [CLS] token.")
        return

    model.eval()

    sample_size = len(dataset)

    feature_names = CATEGORICAL_COLS + CONTINUOUS_COLS
    feature_family = {}
    for col in ["SEX", "EDUCATION", "MARRIAGE", "LIMIT_BAL", "AGE"]:
        feature_family[col] = "Static attributes"
    for col in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
        feature_family[col] = "Repayment status"
    for col in [f"BILL_AMT{i}" for i in range(1, 7)]:
        feature_family[col] = "Bill amounts"
    for col in [f"PAY_AMT{i}" for i in range(1, 7)]:
        feature_family[col] = "Payment amounts"

    loader = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=False)

    sum_weights = torch.zeros(len(feature_names), dtype=torch.float64)
    count_layer_head_case = 0

    with torch.no_grad():
        for batch_x, _ in loader:
            x_cat = batch_x['cat'].to(device)
            x_cont = batch_x['cont'].to(device)
            _, attn_layers = model(x_cat, x_cont, return_attn=True)

            for attn in attn_layers:
                cls_to_features = attn[:, :, 0, 1:]
                sum_weights += cls_to_features.detach().cpu().double().sum(dim=(0, 1))
                count_layer_head_case += cls_to_features.shape[0] * cls_to_features.shape[1]

    avg_weights = (sum_weights / count_layer_head_case).numpy()
    attn_df = pd.DataFrame({
        'feature': feature_names,
        'average_cls_attention_weight': avg_weights,
        'family': [feature_family[f] for f in feature_names],
    }).sort_values('average_cls_attention_weight', ascending=False)
    attn_csv_path = output_dir / 'figure12_attention_by_feature_full_test.csv'
    attn_df.to_csv(attn_csv_path, index=False)

    family_df = (
        attn_df.groupby('family', as_index=False)['average_cls_attention_weight']
        .sum()
        .rename(columns={'average_cls_attention_weight': 'total_cls_attention_mass'})
    )
    family_order = [
        'Static attributes',
        'Repayment status',
        'Bill amounts',
        'Payment amounts',
    ]
    family_df['family'] = pd.Categorical(
        family_df['family'],
        categories=family_order,
        ordered=True,
    )
    family_df = family_df.sort_values('family')
    family_csv_path = output_dir / 'figure12_attention_by_family_full_test.csv'
    family_df.to_csv(family_csv_path, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=220)
    top10 = attn_df.head(10).iloc[::-1]
    axes[0].barh(top10['feature'], top10['average_cls_attention_weight'])
    axes[0].set_title('Top 10 attended features')
    axes[0].set_xlabel('Average [CLS] attention weight')

    axes[1].bar(family_df['family'].astype(str), family_df['total_cls_attention_mass'])
    axes[1].set_title('Attention aggregated by feature family')
    axes[1].set_ylabel('Total [CLS] attention mass')
    axes[1].tick_params(axis='x', rotation=20)
    for i, value in enumerate(family_df['total_cls_attention_mass']):
        axes[1].text(i, value + 0.006, f'{value:.3f}', ha='center', va='bottom', fontsize=8)

    fig.suptitle(
        'Figure 12. Post-hoc attention profile of the final B1-4 Transformer\n'
        f"(average over the full {sample_size:,}-case hold-out test set, all layers and heads)",
        y=1.04,
    )
    fig.tight_layout()
    fig_path = output_dir / 'figure12_attention_profile_full_test.png'
    fig.savefig(fig_path, bbox_inches='tight')
    plt.close(fig)

    print(f"Attention feature CSV saved to {attn_csv_path}")
    print(f"Attention family CSV saved to {family_csv_path}")
    print(f"Attention profile figure saved to {fig_path}")



def main():
    cfg = CONFIG
    set_seed(cfg['seed'])
    run_timestamp = datetime.now().isoformat(timespec='seconds')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    output_dir = Path('results') / cfg['experiment_group']
    output_dir.mkdir(parents=True, exist_ok=True)

    print('=' * 60)
    print('Final Retraining Transformer on Train + Validation (85%)')
    print('=' * 60)
    print(f"Run timestamp: {run_timestamp}")
    print(f"Device: {device}")
    print(f"Model variant: {cfg['variant']}")
    print(f"Fixed final epochs: {cfg['final_epochs']}")

    total_start = time.perf_counter()

    # ---- 1. Load original split ----
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data(cfg['data_path'])

    # ---- 2. Merge train + validation for final retraining ----
    X_train_final = pd.concat([X_train, X_val], axis=0).reset_index(drop=True)
    y_train_final = pd.concat([y_train, y_val], axis=0).reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    print(f"Final train size (train + val): {len(X_train_final)}")
    print(f"Test size: {len(X_test)}")

    # ---- 3. Refit tokenizer ONLY on the merged 85% training data ----
    tokenizer = TokenizerSchemeOne()
    tokenizer.fit(X_train_final)

    X_train_final_tok = tokenizer.transform(X_train_final)
    X_test_tok = tokenizer.transform(X_test)

    train_ds = CreditCardDataset(X_train_final_tok, y_train_final)
    test_ds = CreditCardDataset(X_test_tok, y_test)

    train_gen = torch.Generator()
    train_gen.manual_seed(cfg['seed'])

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg['batch_size'],
        shuffle=True,
        generator=train_gen,
    )
    test_loader = DataLoader(test_ds, batch_size=cfg['batch_size'])

    # ---- 4. Build final model ----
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
    print(f"Trainable parameters: {num_params:,}")

    criterion = build_criterion(y_train_final, device, cfg['use_weighted_bce'])
    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg['final_epochs']
    )

    # ---- 5. Train for a FIXED number of epochs (no early stopping) ----
    epoch_history = []
    epoch_times = []

    print('\n[Training final model]')
    for epoch in range(1, cfg['final_epochs'] + 1):
        t0 = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        scheduler.step()
        dt = time.perf_counter() - t0
        epoch_times.append(dt)

        epoch_history.append({
            'epoch': epoch,
            'train_loss': round(train_loss, 6),
            'train_acc': round(train_acc, 6),
            'epoch_time_sec': round(dt, 4),
        })

        print(
            f"Epoch {epoch:3d}/{cfg['final_epochs']} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Time: {dt:.2f}s"
        )

    # ---- 6. Final evaluation on the hold-out test set ----
    print('\n[Final test evaluation]')
    test_metrics = evaluate(model, test_loader, criterion, device)
    total_training_time = time.perf_counter() - total_start
    avg_epoch_time = sum(epoch_times) / len(epoch_times) if epoch_times else 0.0

    print('=' * 60)
    print(f"Test Results ({cfg['variant']})")
    print('=' * 60)
    print(f"Accuracy  : {test_metrics['acc']:.4f}")
    print(f"Precision : {test_metrics['precision']:.4f}")
    print(f"Recall    : {test_metrics['recall']:.4f}")
    print(f"F1 Score  : {test_metrics['f1']:.4f}")
    print(f"AUC-ROC   : {test_metrics['auc']:.4f}")
    print(f"Avg Epoch : {avg_epoch_time:.2f}s")
    print(f"Total Time: {total_training_time:.2f}s")

    # ---- 7. Save final model ----
    model_path = output_dir / f"final_model_{cfg['variant']}.pt"
    torch.save({
        'model_state': model.state_dict(),
        'config': cfg,
        'vocab_sizes': tokenizer.vocab_sizes,
        'num_params': num_params,
        'final_epochs': cfg['final_epochs'],
        'train_size': len(train_ds),
        'test_size': len(test_ds),
        'avg_epoch_time_sec': avg_epoch_time,
        'total_training_time_sec': total_training_time,
        'test_metrics': {
            'loss': test_metrics['loss'],
            'accuracy': test_metrics['acc'],
            'precision': test_metrics['precision'],
            'recall': test_metrics['recall'],
            'f1': test_metrics['f1'],
            'auc': test_metrics['auc'],
        },
    }, model_path)
    print(f"Model saved to {model_path}")

    # ---- 8. Save epoch history CSV ----
    history_path = output_dir / f"{cfg['experiment_note']}_history.csv"
    with history_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(epoch_history[0].keys()))
        writer.writeheader()
        writer.writerows(epoch_history)
    print(f"Epoch history saved to {history_path}")

    # ---- 9. Save final metrics CSV ----
    result_row = {
        'run_timestamp': run_timestamp,
        'experiment_group': cfg['experiment_group'],
        'experiment_note': cfg['experiment_note'],
        'variant': cfg['variant'],
        'seed': cfg['seed'],
        'train_size': len(train_ds),
        'test_size': len(test_ds),
        'd_model': cfg['d_model'],
        'num_heads': cfg['num_heads'],
        'd_ff': cfg['d_ff'],
        'num_layers_override': cfg['num_layers_override'],
        'dropout': cfg['dropout'],
        'batch_size': cfg['batch_size'],
        'lr': cfg['lr'],
        'weight_decay': cfg['weight_decay'],
        'optimizer': cfg['optimizer'],
        'use_weighted_bce': cfg['use_weighted_bce'],
        'final_epochs': cfg['final_epochs'],
        'test_loss': round(test_metrics['loss'], 6),
        'test_accuracy': round(test_metrics['acc'], 6),
        'test_precision': round(test_metrics['precision'], 6),
        'test_recall': round(test_metrics['recall'], 6),
        'test_f1': round(test_metrics['f1'], 6),
        'test_auc': round(test_metrics['auc'], 6),
        'avg_epoch_time_sec': round(avg_epoch_time, 4),
        'total_training_time_sec': round(total_training_time, 4),
        'model_path': str(model_path),
    }

    results_csv_path = output_dir / 'final_retrain_results.csv'
    write_results_csv(results_csv_path, result_row)
    print(f"Final metrics CSV saved to {results_csv_path}")

    print('\n[Attention profile]')
    save_attention_profile(model, test_ds, device, cfg, output_dir)


if __name__ == '__main__':
    main()

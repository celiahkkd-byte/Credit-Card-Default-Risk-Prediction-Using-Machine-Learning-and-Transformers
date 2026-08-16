## Reproducibility Statement

This project is fully reproducible. Below is the step-by-step experiment process, including the baseline model, key parameters, and all modifications:

### Baseline Model & Parameters

- **Model:** B1-2 (Feature-as-Token Transformer)
- **Key parameters:**
  - `d_model`: 64
  - `num_heads`: 4
  - `d_ff`: 128
  - `num_layers`: 1
  - `dropout`: 0.1
  - `batch_size`: 64 (initial)
  - `lr`: 5e-4
  - `patience`: 10
  - `loss`: weighted BCE
  - `optimizer`: adamw
  - `seed`: 42

### Experiment Process

```bash
poetry run python run_lr.py
poetry run python run_loss.py
poetry run python run_dropout.py
poetry run python run_batch_size.py
```

**Adjust `batch_size` from 64 to 128 in `experiment_utils.py`**

```bash
poetry run python run_patience.py
poetry run python run_seed.py
poetry run python run_model_compare.py
```

**Select model B1-4 as the final model**

```bash
poetry run python train.py
```

All experiment scripts and configuration changes are tracked in the repository. By following the above steps and using the provided scripts, anyone can reproduce the results and model selection process described in this project.
# Scheme 1: Feature-as-Token Transformer for Credit Card Default Prediction

## Overview

This project uses a **Feature-as-Token** Transformer model for binary classification of credit card default prediction (Taiwan credit card dataset, 30,000 samples).

Core approach:

- Each feature is treated as an individual token
- Categorical features are mapped to the hidden space via embedding lookup
- Continuous features are projected to the same dimension via linear projection (or MLP projection in B1-5 / B1-6)
- Tokens are fed into a Transformer Encoder to learn feature interactions
- The current project runs on the cleaned dataset file `cleaned_credit_card_data.csv`

Completed experiments:

- `B1-2` baseline training and hyperparameter tuning on the cleaned dataset
- Learning rate / loss function / dropout / batch size experiments
- Seed stability analysis
- `B1-1 ~ B1-6` model architecture comparison
- Final model selection: `B1-4`
- Result tables and training curves

## Project Structure

```text
.
├── data_preprocessing.py      # Data loading, splitting, tokenization, standardization
├── model.py                   # Model definition (B1-1 to B1-6 variants)
├── train.py                   # Training, validation, testing, early stopping, result logging
├── experiment_results.csv     # Experiment log (appended after each run)
├── best_model_B1-4.pt         # Final selected model checkpoint
├── best_model_B1-5.pt         # Older checkpoint kept for reference only
├── cleaned_credit_card_data.csv # Cleaned dataset used for all current experiments
├── final_retrain_transformer.py # Final retraining on train+val, fixed epoch, test evaluation & export
├── pyproject.toml             # Poetry project config
├── README.md
└── results/
    ├── 2.1lr/                 # Learning rate experiments
    ├── 2.2loss/               # Loss function experiments
    ├── 2.3dropout/            # Dropout experiments
    ├── 2.4batch_size/         # Batch size experiments
    ├── 3seed/                 # Seed stability experiments
    ├── 4model_compare/        # Model architecture comparison
    └── best_model/            # Final best-model run (currently B1-4)
```

Key files:

- `data_preprocessing.py`: Data preprocessing — stratified train/val/test split, categorical index mapping (with OOV), Z-score standardization for continuous features
- `model.py`: `FTTransformer` model class and `build_model()` factory function supporting 6 variants
- `train.py`: Full training pipeline — training loop, validation, early stopping, test evaluation, experiment logging, optional attention visualization

## Model Variants

| Variant  | Aggregation  | Encoder Layers | Type Embedding | Cont. Projection | Description                 |
| -------- | ------------ | :------------: | :------------: | :--------------: | --------------------------- |
| `B1-1` | Mean Pooling |       1       |       No       |      Linear      | Simplest baseline           |
| `B1-2` | [CLS] Token  |       1       |       No       |      Linear      | Standard baseline           |
| `B1-3` | [CLS] Token  |       2       |       No       |      Linear      | Deeper Transformer          |
| `B1-4` | [CLS] Token  |       2       |      Yes       |      Linear      | + feature type embedding    |
| `B1-5` | [CLS] Token  |       2       |      Yes       |       MLP        | + MLP continuous projection |
| `B1-6` | [CLS] Token  |       1       |      Yes       |       MLP        | + type embedding + MLP projection |

All variants share: token embedding, column embedding, embedding dropout, LayerNorm, and a 2-layer MLP classification head.

## Environment Setup

Requires Python `>=3.11`.

Using Poetry:

```bash
pip install poetry
poetry install --no-root
```

Main dependencies: `torch`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

## Default Training Configuration

Current default in `train.py`:

```python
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
  'save_attention_plots': False,
}
```

Key fields:

- `seed`: Fixed random seed for reproducibility
- `experiment_group`: Experiment category (e.g. `baseline`, `lr`, `model_compare`, `best_model`)
- `experiment_note`: Descriptive note for the specific run
- `variant`: Model architecture variant (`B1-1` to `B1-6`)
- `num_layers_override`: Override the default number of encoder layers for a variant (set `None` to use default)
- `use_weighted_bce`: Toggle between standard `BCE` and `weighted BCE` loss
- `optimizer`: Toggle between `Adam` and `AdamW`
- `save_attention_plots`: If `True`, generate attention heatmaps after training; set `False` for batch experiments
- `batch_size`, `lr`, `patience`: See above for current defaults

The current default configuration corresponds to the final selected model setup:
- dataset: `cleaned_credit_card_data.csv`
- model: `B1-4`
- batch size: `128`
- learning rate: `5e-4`
- patience: `10`
- loss: `weighted BCE`

Summary selection rule used in `experiment_summary.py`:
- sensitivity experiments and model comparison are selected primarily by validation AUC
- if validation AUC is tied at 4 decimal places, validation F1 is used as the tie-breaker
- if validation AUC and validation F1 are both tied at 4 decimal places, the default setting in `experiment_utils.py` (`BASE_CONFIG`) is retained


## How to Run


### 1. Standard Model Training/Experiment

```bash
poetry run python train.py
```


Main outputs:
- `best_model_<variant>.pt` — Model weights with the best validation AUC
- `experiment_results.csv` — Main log of all experiments (auto-appended after each run)
- `results/<experiment_group>/<experiment_note>_history.csv` — Training history for each epoch


For attention visualization, set `save_attention_plots=True`:
- `attention_full_<variant>.png` — Global attention heatmap
- `attention_feature_<variant>.png` — Feature-wise attention
- `attention_cls_<variant>.png` — [CLS] attention distribution


### 2. Final Model Retraining and Testing (85% Train+Val, 15% Test)

```bash
poetry run python final_retrain_transformer.py
```


Main process:
- Merge training and validation sets (85%) and refit the preprocessor
- Train for a fixed number of epochs (e.g., 12, no early stopping) on 85% of the data
- Evaluate final metrics only on the unseen 15% test set
- Automatically save the final model, training history, and test results


Main outputs:
- `results/final_retrain_transformer/final_model_B1-4.pt` — Final model weights
- `results/final_retrain_transformer/B1-4_trainval85_fixed_epoch_history.csv` — Training history for each epoch
- `results/final_retrain_transformer/final_retrain_results.csv` — Final test set metrics (AUC, F1, etc.)


> Recommendation: After model selection/hyperparameter tuning, always use `final_retrain_transformer.py` to retrain on 85% of the data and report final performance on the 15% test set to ensure fair evaluation.

## Data Pipeline

```text
Cleaned CSV data
  | load_and_split_data()
Train (70%) / Validation (15%) / Test (15%) — stratified split
  | TokenizerSchemeOne.fit() + transform()
Categorical features -> integer indices (with OOV handling)
Continuous features  -> Z-score standardization (fitted on train only)
  | CreditCardDataset
PyTorch Dataset (x_cat: LongTensor, x_cont: FloatTensor, y: FloatTensor)
```

Note: Standardization statistics (mean, std) are computed from the training set only to prevent data leakage.

## Model Architecture

```text
Input: 9 categorical features + 14 continuous features
  |
Token Embedding:
  - Categorical: Embedding lookup per feature -> (batch, d_model)
  - Continuous:  Linear(1, d_model) [B1-1~B1-4]
                 or MLP: Linear(1,d_model) -> GELU -> Linear(d_model,d_model) [B1-5 / B1-6]
  |
+ Column Embedding (learnable, per feature position)
+ Type Embedding (B1-4 / B1-5 / B1-6 only: 0=categorical, 1=continuous)
  |
Embedding Dropout
  |
Prepend [CLS] token (B1-2 / B1-3 / B1-4 / B1-5 / B1-6)
  |
Transformer Encoder (Pre-LN, GELU activation, batch_first=True)
  - 1 layer: B1-1, B1-2, B1-6
  - 2 layers: B1-3, B1-4, B1-5
  |
Aggregation:
  - Take [CLS] output (B1-2 / B1-3 / B1-4 / B1-5 / B1-6)
  - Mean Pooling over all tokens (B1-1)
  |
LayerNorm -> MLP Head: Linear(64,32) -> GELU -> Dropout -> Linear(32,1) -> Logit
```

## Training Strategy

- Fixed random seed for reproducibility
- Weighted BCE loss (handles class imbalance: ~22% default rate)
- AdamW optimizer with weight decay
- Cosine annealing learning rate scheduler
- Gradient clipping: `max_norm=1.0`
- Early stopping based on validation AUC (patience configurable)

## Experiment Flow

### Phase 1: Baseline Setup

- Use `B1-2` as the baseline model
- Fix data split and preprocessing
- Confirm the training pipeline works correctly

### Phase 2: Training Sensitivity

Tune training hyperparameters on `B1-2`:

- Learning rate: `1e-2 / 5e-3 / 1e-3 / 5e-4/ 1e-4` -> best: `5e-4`
- Loss function: `BCE / weighted BCE` -> best: `weighted BCE`
- Dropout: `0.0 / 0.1 / 0.3` -> best: `0.1`
- Batch size: `32 / 64 / 128` -> best: `128`

### Phase 3: Stability / Robustness Analysis

- Fix training configuration, vary `seed = 42 / 123 / 999`
- Verify `B1-2` training is stable across seeds

### Phase 4: Model Comparison

- Fix training configuration and `seed=42`
- Compare `B1-1 / B1-2 / B1-3 / B1-4 / B1-5 / B1-6`

### Phase 5: Best Model

- Final selected model: `B1-4`
- The default `train.py` configuration is already set to this final model
- Run the selected model with `save_attention_plots=True` if attention visualization is needed

## Results Organization

Results are stored in two layers:

- `experiment_results.csv` — Master log of all experiments (auto-appended per run)
- `results/` — Organized result directories by experiment type

Each experiment directory typically contains:

- `*_results.csv` — Summary table
- `*_results.md` — Formatted summary
- `*_history.csv` — Per-epoch training history

History CSV columns: `epoch`, `train_loss`, `train_acc`, `val_loss`, `val_acc`, `val_precision`, `val_recall`, `val_f1`, `val_auc`, `epoch_time_sec`

## Experiment Summary

| Experiment       | Options                              | Best                       |
| ---------------- | ------------------------------------ | -------------------------- |
| Learning Rate    | `1e-2 / 5e-3 / 1e-3 / 5e-4 / 1e-4` | `5e-4`                   |
| Loss Function    | `BCE / weighted BCE`               | `weighted BCE`           |
| Dropout          | `0.0 / 0.1 / 0.3`                  | `0.1`                    |
| Batch Size       | `32 / 64 / 128`                    | `128`                    |
| Patience         | `5 / 7 / 10 / 15`                  | `10`                     |
| Seed Stability   | `42 / 123 / 999`                   | Stable across seeds        |
| Model Comparison | `B1-1 ~ B1-6`                      | `B1-4` (final selection) |

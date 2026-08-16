# Finance and AI Credit Default Project

This repository contains three related parts of the credit card default prediction project:

- `data_preprocessing`: cleans the original Excel dataset, generates EDA plots, and exports model-ready CSV files.
- `Random Forest`: trains baseline and Bayesian-optimized Random Forest models.
- `Transformer`: trains and evaluates Feature-as-Token Transformer models.

The root `pyproject.toml` provides one shared Poetry environment that contains the dependencies needed by all three folders.

## Environment Setup

Use Python `>=3.11,<3.14`.

From the repository root:

```powershell
poetry install
```

Main dependencies included in the unified environment:

```text
pandas
numpy
scikit-learn
matplotlib
seaborn
openpyxl
xlrd
optuna
torch
python-docx
```

The subfolders still contain their original Poetry files for standalone use, but the recommended workflow is to install once from the root and use the same environment for all scripts.

## Running the Data Pipeline

The preprocessing script expects its input file to be in `data_preprocessing`, so run it from that folder after installing the root environment:

```powershell
poetry shell
cd data_preprocessing
python data_pipeline.py
```

Outputs:

```text
data_preprocessing/plots/
data_preprocessing/cleaned_data/cleaned_credit_card_data.csv
data_preprocessing/cleaned_data/rf_train.csv
data_preprocessing/cleaned_data/rf_val.csv
data_preprocessing/cleaned_data/rf_test.csv
data_preprocessing/cleaned_data/transformer_scheme1_train.csv
data_preprocessing/cleaned_data/transformer_scheme1_val.csv
data_preprocessing/cleaned_data/transformer_scheme1_test.csv
```

## Running Random Forest Models

From the activated root Poetry environment:

```powershell
cd "Random Forest"
python rf_baseline.py
python rf_bayesian_optimization.py
```

The Random Forest scripts expect:

```text
Random Forest/default of credit card clients.csv
```

Generated outputs include model reports and plots such as:

```text
rf_baseline_results.txt
rf_optimized_results.txt
rf_baseline_feature_importance.png
rf_optimized_feature_importance.png
rf_model_evaluation.png
rf_optimization_history.png
```

## Running Transformer Models

From the activated root Poetry environment:

```powershell
cd Transformer
python train.py
```

Experiment scripts can be run in the same way:

```powershell
python run_lr.py
python run_loss.py
python run_dropout.py
python run_batch_size.py
python run_patience.py
python run_seed.py
python run_model_compare.py
```

The Transformer scripts expect:

```text
Transformer/cleaned_credit_card_data.csv
```

## Recommended Full Workflow

```powershell
poetry install
poetry shell

cd data_preprocessing
python data_pipeline.py

cd ..\Random Forest
python rf_baseline.py
python rf_bayesian_optimization.py

cd ..\Transformer
python train.py
```

## Notes

- The scripts use `random_state=42` or `seed=42` where applicable for reproducibility.
- Keep the current working directory inside the relevant subfolder when running scripts, because data paths are currently relative to each script folder.
- If Poetry says `poetry shell` is unavailable, use `poetry env activate` and run the activation command it prints.

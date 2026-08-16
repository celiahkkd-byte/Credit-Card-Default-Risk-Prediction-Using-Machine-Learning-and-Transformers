Random Forest Credit Card Default Prediction
============================================

This project builds Random Forest models to predict whether a credit card client will default on payment in the next month. It includes a baseline Random Forest model and an optimized Random Forest model using Bayesian hyperparameter optimization.

The project is designed for reproducible local execution with Poetry.

Project Structure
-----------------

```text
.
+-- default of credit card clients.csv      # Input dataset
+-- pyproject.toml                          # Poetry project configuration
+-- poetry.lock                             # Locked dependency versions
+-- rf_baseline.py                          # Baseline Random Forest pipeline
+-- rf_bayesian_optimization.py             # Optimized Random Forest pipeline
+-- rf_baseline_results.txt                 # Baseline evaluation report
+-- rf_optimized_results.txt                # Optimized model evaluation report
+-- rf_baseline_feature_importance.png      # Baseline feature importance plot
+-- rf_optimized_feature_importance.png     # Optimized feature importance plot
+-- rf_model_evaluation.png                 # Confusion matrix and ROC curve
+-- rf_optimization_history.png             # Optuna optimization history
```

Dataset
-------

The scripts expect the dataset file below to be placed in the project root:

```text
default of credit card clients.csv
```

The dataset contains 30,000 credit card client records. The target variable is:

```text
default payment next month
```

The baseline script drops the ID column and uses all remaining feature columns. The optimized script uses the following aligned feature set:

```text
Categorical features:
SEX, EDUCATION, MARRIAGE, PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6

Continuous features:
LIMIT_BAL, AGE, BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6,
PAY_AMT1, PAY_AMT2, PAY_AMT3, PAY_AMT4, PAY_AMT5, PAY_AMT6
```

Data Cleaning
-------------

Both Random Forest workflows group unknown or uncommon category values before training:

```text
EDUCATION: 0, 5, 6 -> 4
MARRIAGE: 0 -> 3
```

The data is split using stratified sampling with random seed `42`:

```text
Training set:   70%  / 21,000 rows
Validation set: 15%  / 4,500 rows
Test set:       15%  / 4,500 rows
```

For the optimized model, the training and validation sets are combined into an 85% training pool for 5-fold cross-validation. The final model is then evaluated on the same independent 15% test set.

Environment Setup
-----------------

This project uses Poetry for dependency management.

Install dependencies:

```powershell
poetry install
```

The main dependencies are:

```text
pandas
numpy
scikit-learn
matplotlib
optuna
```

The project supports Python:

```text
>=3.10,<3.14
```

How to Run
----------

Run the baseline Random Forest model:

```powershell
poetry run python rf_baseline.py
```

Run the optimized Random Forest model:

```powershell
poetry run python rf_bayesian_optimization.py
```

Recommended order:

```powershell
poetry run python rf_baseline.py
poetry run python rf_bayesian_optimization.py
```

Running the baseline first allows the optimized script to compare its result against `rf_baseline_results.txt`.

Baseline Model
--------------

File:

```text
rf_baseline.py
```

The baseline model uses:

```text
RandomForestClassifier(random_state=42)
```

It evaluates the model on the independent test set using:

```text
Accuracy
AUC
Classification report
Confusion matrix
Feature importance
```

Baseline result:

```text
Test Accuracy: 0.8167
Test AUC:      0.7570
```

Top baseline features:

```text
PAY_0
AGE
LIMIT_BAL
BILL_AMT1
BILL_AMT2
```

Optimized Model
---------------

File:

```text
rf_bayesian_optimization.py
```

The optimized model uses Optuna for Bayesian optimization:

```text
Sampler: TPESampler
Pruner: SuccessiveHalvingPruner
Trials: 50
Cross-validation: 5-fold StratifiedKFold
Objective metric: AUC
```

The optimized hyperparameter search space is:

```text
n_estimators:       50 to 200
max_depth:          3 to 20
min_samples_split:  2 to 20
min_samples_leaf:   1 to 20
```

Best hyperparameters from the current run:

```text
n_estimators:      177
max_depth:         14
min_samples_split: 11
min_samples_leaf:  19
```

Optimized result:

```text
Best CV AUC:   0.7843
Test Accuracy: 0.8167
Test AUC:      0.7821
```

Compared with the baseline:

```text
AUC Improvement:      +0.0251
Accuracy Improvement: -0.0000
```

Generated Outputs
-----------------

The scripts generate text reports and visualizations:

```text
rf_baseline_results.txt
rf_optimized_results.txt
rf_baseline_feature_importance.png
rf_optimized_feature_importance.png
rf_model_evaluation.png
rf_optimization_history.png
```

`rf_model_evaluation.png` contains the optimized model confusion matrix and ROC curve. `rf_optimization_history.png` shows the Optuna trial history and best AUC progression.

Notes
-----

- The Random Forest scripts use `random_state=42` for reproducibility.
- The optimized model sets `n_jobs=1` to avoid multiprocessing issues in some local or notebook environments.
- If the optimized script cannot find `rf_baseline_results.txt`, it will still run but will skip the baseline comparison section.
- Output metrics may change slightly if dependency versions, Python versions, or dataset contents change.

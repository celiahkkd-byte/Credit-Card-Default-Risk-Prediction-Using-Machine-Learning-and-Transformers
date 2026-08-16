"""
Credit Card Default Prediction - Optimized Random Forest (Jupyter Ready)
Features: Optuna Bayesian Optimization + Successive Halving Pruning + 5-Fold CV
"""

import pandas as pd
import numpy as np
import warnings
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix, RocCurveDisplay, ConfusionMatrixDisplay
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import SuccessiveHalvingPruner


# 0. Environment & Parameter Settings
warnings.filterwarnings('ignore')
plt.rcdefaults()  # Reset to system default English font to avoid Matplotlib errors

RANDOM_SEED = 42
N_TRIALS = 50  


# 1. Load & Split Data (Strictly Aligned with Transformer Model)
print("="*60)
print("1. Loading Data and Splitting (Strict Alignment with Transformer)")
print("="*60)

file_name = 'default of credit card clients.csv' 

try:
    df = pd.read_csv(file_name, header=1, encoding='utf-8-sig')
except Exception:
    df = pd.read_csv(file_name, header=1, encoding='utf-8', encoding_errors='ignore')

CATEGORICAL_COLS = ['SEX', 'EDUCATION', 'MARRIAGE', 'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
CONTINUOUS_COLS = ['LIMIT_BAL', 'AGE', 'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6', 'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']
TARGET_COL = 'default payment next month'

X_tf = df[CATEGORICAL_COLS + CONTINUOUS_COLS]
y_tf = df[TARGET_COL]

X_train_tf, X_temp, y_train_tf, y_temp = train_test_split(X_tf, y_tf, test_size=0.3, random_state=42, stratify=y_tf)
X_val_tf, X_test, y_val_tf, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

X_train_cv = pd.concat([X_train_tf, X_val_tf], axis=0).reset_index(drop=True)
y_train_cv = pd.concat([y_train_tf, y_val_tf], axis=0).reset_index(drop=True)

X_test = X_test.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

print("Executing RF-Specific Data Cleaning (Grouping unknown categories)...")
X_train_cv['EDUCATION'] = X_train_cv['EDUCATION'].replace([0, 5, 6], 4)
X_train_cv['MARRIAGE'] = X_train_cv['MARRIAGE'].replace(0, 3)

X_test['EDUCATION'] = X_test['EDUCATION'].replace([0, 5, 6], 4)
X_test['MARRIAGE'] = X_test['MARRIAGE'].replace(0, 3)

y_train_cv = y_train_cv.values
y_test = y_test.values

print(f"Combined CV Train shape for RF: {X_train_cv.shape} (70% + 15%)")
print(f"Strictly Aligned Test shape for RF: {X_test.shape} (15% - Same as Transformer)")


# 2. Define Objective Function with Pruning
def objective(trial):
    param = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 200),
        'max_depth': trial.suggest_int('max_depth', 3, 20),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 20),
        'random_state': RANDOM_SEED,
        'n_jobs': 1  # Keep at 1 to prevent multiprocessing kernel crashes
    }
    
    rf = RandomForestClassifier(**param)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    
    scores = []
    # Manually iterate through folds to allow Optuna to evaluate intermediate results
    for step, (train_idx, val_idx) in enumerate(cv.split(X_train_cv, y_train_cv)):
        X_fold_train, X_fold_val = X_train_cv.iloc[train_idx], X_train_cv.iloc[val_idx]
        y_fold_train, y_fold_val = y_train_cv[train_idx], y_train_cv[val_idx]
        
        rf.fit(X_fold_train, y_fold_train)
        fold_auc = roc_auc_score(y_fold_val, rf.predict_proba(X_fold_val)[:, 1])
        scores.append(fold_auc)
        
        # Report current fold score to Optuna; prune if performance is unpromising
        trial.report(fold_auc, step)
        if trial.should_prune():
            raise optuna.TrialPruned()
            
    return np.mean(scores)


# 3. Execute Bayesian Optimization
print("\n" + "="*60)
print(f"2. Starting Bayesian Optimization (Successive Halving Pruner, {N_TRIALS} Trials)")
print("="*60)

study = optuna.create_study(
    direction='maximize', 
    sampler=TPESampler(seed=RANDOM_SEED),
    pruner=SuccessiveHalvingPruner(min_resource=1, reduction_factor=2)
)
study.optimize(objective, n_trials=N_TRIALS)


# 4. Train & Evaluate Final Model
print("\n" + "="*60)
print("3. Training Final Model on 85% Data")
print("="*60)

final_rf = RandomForestClassifier(**study.best_params, random_state=RANDOM_SEED, n_jobs=1)
final_rf.fit(X_train_cv, y_train_cv)

y_pred = final_rf.predict(X_test)
y_pred_proba = final_rf.predict_proba(X_test)[:, 1]

final_accuracy = accuracy_score(y_test, y_pred)
final_auc = roc_auc_score(y_test, y_pred_proba)
cm = confusion_matrix(y_test, y_pred)

print(f" Final Test Accuracy: {final_accuracy:.4f}")
print(f" Final Test AUC: {final_auc:.4f}")


# 5. Generate Full Text Report 
print("\n" + "="*60)
print("4. Generating Detailed Evaluation Report with Comparison")
print("="*60)

baseline_info = "Baseline results not found."
improvement_info = ""

try:
    import re
    with open('rf_baseline_results.txt', 'r', encoding='utf-8') as f:
        content = f.read()
        b_auc = float(re.search(r'Test Set AUC: ([\d.]+)', content).group(1))
        b_acc = float(re.search(r'Test Set Accuracy: ([\d.]+)', content).group(1))
        
        auc_imp = final_auc - b_auc
        acc_imp = final_accuracy - b_acc
        
        baseline_info = f"Baseline AUC: {b_auc:.4f}, Baseline Accuracy: {b_acc:.4f}"
        improvement_info = (
            f"Comparison with Baseline:\n"
            f"  AUC Improvement:      {auc_imp:+.4f}\n"
            f"  Accuracy Improvement: {acc_imp:+.4f}\n"
        )
        print(f"[OK] Comparison loaded: AUC {auc_imp:+.4f}")
except Exception:
    print("! Baseline report not found or unreadable. Skipping comparison in text file.")

feature_importances = pd.DataFrame({
    'feature': X_train_cv.columns,
    'importance': final_rf.feature_importances_
}).sort_values('importance', ascending=False)

with open('rf_optimized_results.txt', 'w', encoding='utf-8') as f:
    f.write("Credit Card Default Prediction - Optimized Random Forest Report\n")
    f.write("="*60 + "\n\n")
    
    # 1. Configuration
    f.write("Optimization Configuration:\n")
    f.write(f"  Method: Bayesian Optimization (Optuna TPE + Successive Halving)\n")
    f.write(f"  Trials: {N_TRIALS}\n")
    f.write(f"  Cross-Validation: 5-Fold\n")
    f.write(f"  Objective Metric: AUC\n\n")
    
    # 2. Comparison Summary 
    f.write("Model Performance Comparison:\n")
    f.write("-" * 30 + "\n")
    if improvement_info:
        f.write(improvement_info)
    else:
        f.write("  Baseline data not available for comparison.\n")
    f.write("-" * 30 + "\n\n")
    
    # 3. Best Results
    f.write(f"Best CV AUC Score: {study.best_value:.4f}\n\n")
    f.write("Best Hyperparameters:\n")
    for key, value in study.best_params.items():
        f.write(f"  {key}: {value}\n")
    f.write("\n")
    
    # 4. Final Performance
    f.write(f"Independent Test Set Performance (15%):\n")
    f.write(f"  Accuracy: {final_accuracy:.4f}\n")
    f.write(f"  AUC:      {final_auc:.4f}\n\n")
    
    # 5. Detailed Reports
    f.write("Detailed Classification Report:\n")
    f.write(classification_report(y_test, y_pred, target_names=['No Default (0)', 'Default (1)'], digits=4))
    
    f.write("\nConfusion Matrix:\n")
    f.write(str(cm))
    
    f.write("\n\nTop 10 Feature Importances:\n")
    f.write("-" * 45 + "\n")
    f.write(feature_importances.head(10).to_string(index=False, justify='left'))
    f.write("\n" + "-" * 45 + "\n")

print("[OK] Report saved successfully: rf_optimized_results.txt")


# 6. Render Visualizations
print("\n" + "="*60)
print("5. Rendering Visualizations")
print("="*60)

# Plot 1: Confusion Matrix & ROC Curve
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
cmd = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Default', 'Default'])
cmd.plot(ax=axes[0], cmap='Blues', values_format='d')
axes[0].set_title('Confusion Matrix (Optimized RF)', fontsize=14)

RocCurveDisplay.from_predictions(y_test, y_pred_proba, ax=axes[1], name=f'Optimized RF (AUC={final_auc:.4f})', color='darkorange', linewidth=2)
axes[1].plot([0, 1], [0, 1], 'k--', label='Random Guess')
axes[1].set_title('ROC Curve', fontsize=14)
axes[1].legend()
plt.tight_layout()
plt.savefig('rf_model_evaluation.png', dpi=300, bbox_inches='tight')

# Plot 2: Optimization History (with Pruning)
fig2, ax2 = plt.subplots(1, 1, figsize=(10, 5))

# Filter out None values to prevent plotting errors caused by pruned trials
valid_trials = [t for t in study.trials if t.value is not None]
trial_numbers = [t.number for t in valid_trials]
trial_values = [t.value for t in valid_trials]

ax2.plot(trial_numbers, trial_values, 'b-', alpha=0.3, label='All Completed Trials')

# Calculate and plot cumulative best score
if len(trial_values) > 0:
    best_values = np.maximum.accumulate(trial_values)
    ax2.plot(trial_numbers, best_values, 'r-', linewidth=2.5, label='Best AUC', marker='o', markersize=4)

ax2.set_title('Bayesian Optimization History (with Pruning)', fontsize=14)
ax2.set_xlabel('Trial Number', fontsize=12)
ax2.set_ylabel('CV AUC Score', fontsize=12)
ax2.legend(loc='lower right')
ax2.grid(True, alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig('rf_optimization_history.png', dpi=300, bbox_inches='tight')

# Plot 3: Feature Importance
fig3, ax3 = plt.subplots(figsize=(10, 6))
top10_features = feature_importances.head(10)

colors_opt = plt.cm.plasma(np.linspace(0.1, 0.9, len(top10_features)))

ax3.barh(top10_features['feature'][::-1], top10_features['importance'][::-1], color=colors_opt, edgecolor='black')

ax3.set_xlabel('Importance Score', fontsize=12)
ax3.set_title('Top 10 Feature Importances (Optimized RF)', fontsize=14)
ax3.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('rf_optimized_feature_importance.png', dpi=300, bbox_inches='tight')

plt.show() 
print("\n All processes completed successfully")

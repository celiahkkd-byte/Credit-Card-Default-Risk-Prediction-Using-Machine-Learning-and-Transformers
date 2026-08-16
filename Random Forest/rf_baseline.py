"""
Credit Card Default Prediction - Random Forest Baseline Model
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
import warnings
import matplotlib.pyplot as plt


# 0. Environment Setup
warnings.filterwarnings('ignore')


# 1. Load Local Dataset
print("="*60)
print("1. Loading Local Dataset")
print("="*60)

file_name = 'default of credit card clients.csv'

try:
    df = pd.read_csv(file_name, header=1, encoding='utf-8-sig')
except TypeError:
    df = pd.read_csv(file_name, header=1, encoding='utf-8', encoding_errors='ignore')
df['EDUCATION'] = df['EDUCATION'].replace([0, 5, 6], 4)
df['MARRIAGE'] = df['MARRIAGE'].replace(0, 3)

print("Successfully loaded CSV file!")
print("\nFirst 5 rows preview:")
print(df.head())

# Separate features and target (assumes ID is first col, target is last)
id_col = df.columns[0]      
target_col = df.columns[-1] 

X = df.drop(columns=[id_col, target_col])
y = df[target_col].values

print(f"\nDropped ID column: {id_col}")
print(f"Target column: {target_col}")
print(f"Feature matrix X shape: {X.shape}")
print(f"Target vector y shape: {y.shape}")


# 2. Train/Validation/Test Split (70/15/15)
print("\n" + "="*60)
print("2. Train/Validation/Test Split (70% / 15% / 15% Stratified)")
print("="*60)

RANDOM_SEED = 42 

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_SEED, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=RANDOM_SEED, stratify=y_temp
)

print(f"Baseline Train size: {X_train.shape[0]}")
print(f"Baseline Test size: {X_test.shape[0]} (Same as Optimized/Transformer)")


# 3. Train Baseline Model
print("\n" + "="*60)
print("3. Training Baseline Model (Default RF Parameters)")
print("="*60)

rf_baseline = RandomForestClassifier(random_state=42)

print("Training model, please wait...")
rf_baseline.fit(X_train, y_train)
print("Model training completed!")


# 4. Model Evaluation (on Test Set)
print("\n" + "="*60)
print("4. Model Evaluation (on Test Set)")
print("="*60)

# Predict classes and probabilities on the hold-out test set
y_pred = rf_baseline.predict(X_test)
y_pred_proba = rf_baseline.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_proba)

print(f"Accuracy: {accuracy:.4f}")
print(f"AUC: {auc:.4f}\n")

print("Detailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=['No Default (0)', 'Default (1)'], digits=4))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# 5. Feature Importance Analysis
print("\n" + "="*60)
print("5. Feature Importance Analysis (Top 10)")
print("="*60)

feature_importances = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_baseline.feature_importances_
}).sort_values('importance', ascending=False)
top10_features = feature_importances.head(10)
print(top10_features)

plt.figure(figsize=(10, 6))
colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(top10_features)))
plt.barh(top10_features['feature'][::-1], top10_features['importance'][::-1], color=colors, edgecolor='black')
plt.xlabel('Importance Score', fontsize=12)
plt.title('Top 10 Feature Importances (Baseline RF)', fontsize=14)
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('rf_baseline_feature_importance.png', dpi=300, bbox_inches='tight')
print("\n[OK] Feature importance plot saved to: rf_baseline_feature_importance.png")

# 6. Results Summary (Console Output)
print("\n" + "="*60)
print("6. Results Summary")
print("="*60)

results = {
    'model': 'RandomForestClassifier (Default Parameters)',
    'accuracy': accuracy,
    'auc': auc,
    'train_size': X_train.shape[0],
    'val_size': X_val.shape[0],
    'test_size': X_test.shape[0],
    'default_rate_train': y_train.mean(),
    'default_rate_val': y_val.mean(),
    'default_rate_test': y_test.mean()
}

print("\nModel Performance Summary:")
for key, value in results.items():
    if isinstance(value, float):
        print(f"  {key}: {value:.4f}")
    else:
        print(f"  {key}: {value}")


# 7. Save Evaluation Report (Text File)
print("\n" + "="*60)
print("7. Saving Evaluation Report")
print("="*60)

# Save comprehensive model performance to text file
with open('rf_baseline_results.txt', 'w', encoding='utf-8') as f:
    f.write("Credit Card Default Prediction - RF Baseline Model Results\n")
    f.write("="*60 + "\n\n")
    f.write(f"Model: RandomForestClassifier (Default Parameters)\n")
    f.write(f"Training Set Size (70%): {X_train.shape[0]}\n")
    f.write(f"Validation Set Size (15%): {X_val.shape[0]}\n")
    f.write(f"Test Set Size (15%): {X_test.shape[0]}\n")
    f.write(f"Train Default Rate: {y_train.mean():.2%}\n")
    f.write(f"Validation Default Rate: {y_val.mean():.2%}\n")
    f.write(f"Test Default Rate: {y_test.mean():.2%}\n\n")
    f.write(f"Test Set Accuracy: {accuracy:.4f}\n")
    f.write(f"Test Set AUC: {auc:.4f}\n\n")
    f.write("Classification Report (Test Set):\n")
    f.write(classification_report(y_test, y_pred, target_names=['No Default (0)', 'Default (1)'], digits=4))
    f.write("\nConfusion Matrix:\n")
    f.write(str(confusion_matrix(y_test, y_pred)))
    f.write("\n\nTop 10 Feature Importances:\n")
    f.write("-" * 45 + "\n")
    f.write(feature_importances.head(10).to_string(index=False, justify='left'))
    f.write("\n" + "-" * 45 + "\n")

print("[OK] Baseline results successfully saved to: rf_baseline_results.txt")
print("\n Baseline Pipeline Completed")

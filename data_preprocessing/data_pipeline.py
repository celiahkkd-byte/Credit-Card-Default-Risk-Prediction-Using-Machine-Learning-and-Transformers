import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Create output directories for plots and cleaned data
plots_dir = 'plots'
data_dir = 'cleaned_data'
os.makedirs(plots_dir, exist_ok=True)
os.makedirs(data_dir, exist_ok=True)

# Load dataset from Excel file
print("Reading .xls data file...")
df = pd.read_excel('default of credit card clients.xls', header=1)
df.rename(columns={'default payment next month': 'DEFAULT'}, inplace=True)

print(f"Dataset shape: {df.shape}")
print(f"Total NaN values: {df.isnull().sum().sum()}")

sns.set_theme(style="whitegrid")

# Generate the full cleaned dataset used by downstream models
print("\nGenerating cleaned full dataset...")

AMOUNT_COLS = [
    'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3',
    'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
    'PAY_AMT1',  'PAY_AMT2',  'PAY_AMT3',
    'PAY_AMT4',  'PAY_AMT5',  'PAY_AMT6',
]

cleaned_df = df.copy()
cleaned_df['EDUCATION'] = cleaned_df['EDUCATION'].apply(
    lambda x: 4 if x not in [1, 2, 3] else x
)
cleaned_df['MARRIAGE'] = cleaned_df['MARRIAGE'].apply(
    lambda x: 3 if x not in [1, 2] else x
)

full_data_scaler = StandardScaler()
cleaned_df[[f'{col}_std' for col in AMOUNT_COLS]] = full_data_scaler.fit_transform(
    cleaned_df[AMOUNT_COLS]
)

cleaned_df['AGE_Bin'] = pd.cut(
    cleaned_df['AGE'],
    bins=[20, 30, 40, 50, np.inf],
    labels=False,
    include_lowest=True
).astype(int)

cleaned_df['LIMIT_BAL_Bin'] = pd.qcut(
    cleaned_df['LIMIT_BAL'],
    q=4,
    labels=False,
    duplicates='drop'
).astype(int)

cleaned_df.to_csv(f'{data_dir}/cleaned_credit_card_data.csv', index=False)
print(f"  Saved: {data_dir}/cleaned_credit_card_data.csv")

# Generate basic visualizations
print("\nGenerating Phase 1 EDA plots...")

# Plot 1: Default ratio pie chart
plt.figure(figsize=(6, 6))
df['DEFAULT'].value_counts().plot.pie(
    autopct='%1.1f%%', colors=['#66b3ff', '#ff9999'], startangle=90)
plt.ylabel('')
plt.savefig(f'{plots_dir}/01_Default_Ratio.png', dpi=300, bbox_inches='tight')
plt.close()

# Plot 2: Age distribution histogram
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='AGE', hue='DEFAULT', multiple="stack", bins=30, palette='magma')
plt.xlabel('Age')
plt.ylabel('Count')
plt.savefig(f'{plots_dir}/02_Age_Distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# Plot 3: Credit limit density curve
plt.figure(figsize=(10, 6))
sns.kdeplot(data=df, x='LIMIT_BAL', hue='DEFAULT', fill=True, common_norm=False, palette='crest')
plt.xlabel('Credit Limit (NT$)')
plt.ylabel('Density')
plt.savefig(f'{plots_dir}/03_Credit_Limit.png', dpi=300, bbox_inches='tight')
plt.close()

# Plot 4: Repayment status distribution
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='PAY_0', hue='DEFAULT', palette='Set2')
plt.xlabel('Repayment Status (-1=Duly, 1+=Months Delayed)')
plt.ylabel('Count')
plt.savefig(f'{plots_dir}/04_PAY_0_Distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# Plot 5: Feature correlation analysis
plt.figure(figsize=(12, 10))
cols_for_corr = ['LIMIT_BAL', 'AGE', 'PAY_0', 'PAY_2', 'PAY_3',
                 'BILL_AMT1', 'PAY_AMT1', 'DEFAULT']
sns.heatmap(df[cols_for_corr].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.savefig(f'{plots_dir}/05_Correlation_Heatmap.png', dpi=300, bbox_inches='tight')
plt.close()

print("  Figures 1-5 saved.")

# Generate advanced visualizations
print("\nGenerating Phase 2 EDA plots...")

# Plot 6: Payment delay trends over months
# Left: default rates by payment status across months
# Right: comparison of earliest vs latest month
pay_col_map = {
    'Sep (PAY_0)': 'PAY_0',
    'Aug (PAY_2)': 'PAY_2',
    'Jul (PAY_3)': 'PAY_3',
    'Jun (PAY_4)': 'PAY_4',
    'May (PAY_5)': 'PAY_5',
    'Apr (PAY_6)': 'PAY_6',
}

# Calculate default rates for each payment delay status
delay_statuses = [1, 2, 3]
records = []
for month_label, col in pay_col_map.items():
    for status in delay_statuses:
        subset = df[df[col] == status]
        if len(subset) > 30:  # filter out small groups
            rate = subset['DEFAULT'].mean()
            records.append({
                'Month': month_label,
                'Delay (months)': str(status),
                'Default Rate': rate
            })
bar_df = pd.DataFrame(records)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Left: grouped bar - default rate by delay status across months
month_order = list(pay_col_map.keys())
sns.barplot(
    data=bar_df,
    x='Month', y='Default Rate', hue='Delay (months)',
    order=month_order,
    palette='OrRd',
    ax=axes[0]
)
axes[0].set_xlabel('Month (most recent to oldest)')
axes[0].set_ylabel('Default Rate')
axes[0].yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
axes[0].legend(title='Delay (months)', fontsize=9)
axes[0].tick_params(axis='x', labelsize=8)

# Right: PAY_0 vs PAY_6 line plot by repayment status
for col, label, color in zip(['PAY_0', 'PAY_6'],
                              ['Sep 2005 (PAY_0)', 'Apr 2005 (PAY_6)'],
                              ['coral', 'steelblue']):
    grp = df.groupby(col)['DEFAULT'].mean()
    axes[1].plot(grp.index, grp.values, marker='o', label=label,
                 color=color, linewidth=2, markersize=7)
axes[1].set_xlabel('Repayment Status (-1=Duly, 1=1-month delay, ...)')
axes[1].set_ylabel('Default Rate')
axes[1].yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
axes[1].legend()

plt.tight_layout()
plt.savefig(f'{plots_dir}/06_PAY_Temporal_Trend.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Figure 6 saved: Payment delay temporal trends")

# Plot 7: Default rates by demographic groups
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

demo_config = {
    'SEX':       {1: 'Male', 2: 'Female'},
    'EDUCATION': {1: 'Graduate', 2: 'University', 3: 'High School', 4: 'Others'},
    'MARRIAGE':  {1: 'Married', 2: 'Single', 3: 'Others'}
}

for ax, (col, label_map) in zip(axes, demo_config.items()):
    grp = df.groupby(col)['DEFAULT'].mean().reset_index()
    grp[col] = grp[col].map(label_map)
    sns.barplot(
        data=grp,
        x=col,
        y='DEFAULT',
        hue=col,
        ax=ax,
        palette='pastel',
        edgecolor='gray',
        legend=False
    )
    ax.set_ylabel('Default Rate')
    ax.set_xlabel(col)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.set_ylim(0, grp['DEFAULT'].max() * 1.3)
    for bar in ax.patches:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.003,
                f'{bar.get_height():.1%}',
                ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(f'{plots_dir}/07_Demographic_Default_Rates.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Figure 7 saved: Demographic analysis")

# Plot 8: Payment behavior analysis
# Left: repayment ratio trends
# Right: absolute bill and payment amounts
bill_cols    = ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3',
                'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']
pay_amt_cols = ['PAY_AMT1',  'PAY_AMT2',  'PAY_AMT3',
                'PAY_AMT4',  'PAY_AMT5',  'PAY_AMT6']
month_labels_short = ['Sep', 'Aug', 'Jul', 'Jun', 'May', 'Apr']

ratio_records = []
for flag, group_label in [(0, 'No Default'), (1, 'Default')]:
    subset = df[df['DEFAULT'] == flag]
    for i, (b_col, p_col) in enumerate(zip(bill_cols, pay_amt_cols)):
        # calculate payment ratio, limit extreme values
        ratio = (subset[p_col] / subset[b_col].replace(0, np.nan)).clip(0, 2)
        ratio_records.append({
            'Month': month_labels_short[i],
            'Group': group_label,
            'Repayment Ratio': ratio.mean()
        })

ratio_df = pd.DataFrame(ratio_records)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: repayment ratio line plot
for group, color in [('No Default', 'steelblue'), ('Default', 'coral')]:
    sub = ratio_df[ratio_df['Group'] == group]
    axes[0].plot(sub['Month'], sub['Repayment Ratio'],
                 marker='o', label=group, color=color, linewidth=2)
axes[0].set_xlabel('Month (most recent to oldest)')
axes[0].set_ylabel('Avg Repayment Ratio (PAY_AMT / BILL_AMT)')
axes[0].legend()
axes[0].yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda x, _: f'{x:.2f}'))

# Right: absolute bill and payment amounts side by side for context
x_labels = month_labels_short
for flag, group_label, color in [(0, 'No Default', 'steelblue'), (1, 'Default', 'coral')]:
    subset = df[df['DEFAULT'] == flag]
    bill_means = subset[bill_cols].mean().values
    pay_means  = subset[pay_amt_cols].mean().values
    axes[1].plot(x_labels, bill_means, marker='o', linestyle='-',
                 label=f'{group_label} - Bill', color=color, linewidth=2)
    axes[1].plot(x_labels, pay_means, marker='s', linestyle='--',
                 label=f'{group_label} - Payment', color=color, linewidth=1.5, alpha=0.7)

axes[1].set_xlabel('Month (most recent to oldest)')
axes[1].set_ylabel('Amount (NT$)')
axes[1].legend(fontsize=8)
axes[1].yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda x, _: f'{x/1000:.0f}k'))

plt.tight_layout()
plt.savefig(f'{plots_dir}/08_Repayment_Analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Figure 8 saved: Payment behavior analysis")

# Split data into train, validation, test sets
print("\nSplitting dataset 70 / 15 / 15 (stratified)...")

if 'ID' in df.columns:
    df = df.drop(columns=['ID'])

X = df.drop(columns=['DEFAULT'])
y = df['DEFAULT']

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

print(f"  Train: {len(X_train)} ({len(X_train)/len(X):.0%}) | "
      f"Val: {len(X_val)} ({len(X_val)/len(X):.0%}) | "
      f"Test: {len(X_test)} ({len(X_test)/len(X):.0%})")

# Prepare data for Random Forest model
print("\nPreparing Random Forest data...")

def clean_anomalies(X_split):
    out = X_split.copy()
    out['EDUCATION'] = out['EDUCATION'].apply(lambda x: 4 if x not in [1, 2, 3] else x)
    out['MARRIAGE']  = out['MARRIAGE'].apply(lambda x: 3 if x not in [1, 2] else x)
    return out

rf_train = clean_anomalies(X_train)
rf_val   = clean_anomalies(X_val)
rf_test  = clean_anomalies(X_test)

pd.concat([rf_train, y_train], axis=1).to_csv(f'{data_dir}/rf_train.csv', index=False)
pd.concat([rf_val,   y_val],   axis=1).to_csv(f'{data_dir}/rf_val.csv',   index=False)
pd.concat([rf_test,  y_test],  axis=1).to_csv(f'{data_dir}/rf_test.csv',  index=False)
print("  Saved: rf_train/val/test.csv")
print("  Anomalies cleaned. No standardisation applied.")

# Prepare data for Transformer model
print("\nPreparing Transformer Scheme 1 data...")

CONT_COLS = [
    'LIMIT_BAL', 'AGE',
    'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3',
    'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
    'PAY_AMT1',  'PAY_AMT2',  'PAY_AMT3',
    'PAY_AMT4',  'PAY_AMT5',  'PAY_AMT6',
]

# Keep original categorical values for neural network processing
scaler = StandardScaler()
scaler.fit(X_train[CONT_COLS])

X_train_tf = X_train.copy()
X_val_tf   = X_val.copy()
X_test_tf  = X_test.copy()

X_train_tf[CONT_COLS] = scaler.transform(X_train[CONT_COLS])
X_val_tf[CONT_COLS]   = scaler.transform(X_val[CONT_COLS])
X_test_tf[CONT_COLS]  = scaler.transform(X_test[CONT_COLS])

pd.concat([X_train_tf, y_train], axis=1).to_csv(
    f'{data_dir}/transformer_scheme1_train.csv', index=False)
pd.concat([X_val_tf,   y_val],   axis=1).to_csv(
    f'{data_dir}/transformer_scheme1_val.csv',   index=False)
pd.concat([X_test_tf,  y_test],  axis=1).to_csv(
    f'{data_dir}/transformer_scheme1_test.csv',  index=False)

print("  Saved: transformer_scheme1_train/val/test.csv")
print("  Continuous: Z-score standardised (fit on train only).")
print("  Categorical: original codes retained (OOV handled by model).")

# Print summary
print("\n========== All tasks completed ==========")
print(f"EDA plots        -> {plots_dir}/")
print(f"  Fig 1-5: basic EDA")
print(f"  Fig 6:   PAY temporal trend (grouped bar + line)")
print(f"  Fig 7:   demographic default rates")
print(f"  Fig 8:   repayment ratio + absolute amounts (revised)")
print(f"RF data          -> {data_dir}/rf_train/val/test.csv")
print(f"Transformer data -> {data_dir}/transformer_scheme1_train/val/test.csv")
print(f"Split            -> 70% / 15% / 15% (stratified)")
print("=========================================")

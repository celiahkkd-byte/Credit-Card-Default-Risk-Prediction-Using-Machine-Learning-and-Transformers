import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader

# 1. Define feature columns and target
CATEGORICAL_COLS = ['SEX', 'EDUCATION', 'MARRIAGE', 'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
CONTINUOUS_COLS = ['LIMIT_BAL', 'AGE', 'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6', 'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']
TARGET_COL = 'default payment next month'

def load_and_split_data(file_path):
    """
    Load data from CSV and split into Train (70%), Validation (15%), and Test (15%) sets.
    Uses stratified sampling to maintain the target distribution across all splits.
    """

    if file_path.endswith('.xlsx'):
        df = pd.read_excel(file_path, header=1, engine='openpyxl')
    elif file_path.endswith('.xls'):
        df = pd.read_excel(file_path, header=1, engine='xlrd')
    elif file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_path}")
    
    # Debug output of all column names to help locate the target column
    print("[Data Preprocessing] File columns:", df.columns.tolist())
    # Automatically detect the target column name
    possible_targets = [
        'default payment next month', 'default', 'DEFAULT', 'Default', 'target', 'label', 'y'
    ]
    for col in possible_targets:
        if col in df.columns:
            target_col = col
            break
    else:
        raise KeyError(f"The target column could not be found. Please check the data file. Supported column names: {possible_targets}")
    X = df[CATEGORICAL_COLS + CONTINUOUS_COLS]
    y = df[target_col]
    
    # First split: 70% Train, 30% Temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Second split: Divide the temporary set equally into Validation and Test sets (15% each)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test

class TokenizerSchemeOne:
    """
    Tokenizer for Scheme 1 (Feature-as-Token).
    Processes continuous features with Z-score standardization and categorical features with index mapping.
    """
    def __init__(self):
        self.scaler = StandardScaler()
        self.cat_mappings = {} # Dictionary to store index mappings for each categorical feature
        self.vocab_sizes = {}  # Dictionary to store the vocabulary size for each categorical feature

    def fit(self, X_train):
        """
        Fit the tokenizer ONLY on the training data to prevent data leakage.
        """
        # Fit scaler for continuous features
        self.scaler.fit(X_train[CONTINUOUS_COLS])
        
        # Build index mappings for categorical features
        for col in CATEGORICAL_COLS:
            unique_values = sorted(X_train[col].unique())
            # Map each unique original value to an integer index starting from 0
            self.cat_mappings[col] = {val: idx for idx, val in enumerate(unique_values)}
            # Reserve an index for Out-Of-Vocabulary (OOV) / unseen values
            self.vocab_sizes[col] = len(unique_values) + 1 

    def transform(self, X):
        """
        Apply the fitted transformations to any given dataset.
        """
        X_processed = X.copy()
        
        # Standardize continuous features
        X_processed[CONTINUOUS_COLS] = self.scaler.transform(X[CONTINUOUS_COLS])
        
        # Transform categorical features to integer indices
        for col in CATEGORICAL_COLS:
            mapping = self.cat_mappings[col]
            unk_idx = self.vocab_sizes[col] - 1 # The reserved OOV index
            
            # Map values; assign the OOV index if a value was not seen during fitting
            X_processed[col] = X[col].map(mapping).fillna(unk_idx).astype(int)
            
        return X_processed

class CreditCardDataset(Dataset):
    """
    PyTorch Dataset wrapper for the tokenized credit card data.
    Outputs distinct tensors for categorical and continuous tokens.
    """
    def __init__(self, X_processed, y_labels):
        # Convert continuous features to Float32 tensors (for Linear Projection)
        self.x_cont = torch.tensor(X_processed[CONTINUOUS_COLS].values, dtype=torch.float32)
        # Convert categorical features to Long tensors (for Embedding Lookup)
        self.x_cat = torch.tensor(X_processed[CATEGORICAL_COLS].values, dtype=torch.long)
        # Convert labels to Float32 tensors (for BCEWithLogitsLoss)
        self.y = torch.tensor(y_labels.values, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        # Return a dictionary separating categorical and continuous inputs
        return {
            'cat': self.x_cat[idx],
            'cont': self.x_cont[idx]
        }, self.y[idx]

if __name__ == "__main__":
    # --- Execution Pipeline ---
    
    # Note: Replace this with the actual filename if different
    file_path = "cleaned_credit_card_data.csv" 
    
    # 1. Split the data
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data(file_path)
    
    # 2. Initialize and fit the Tokenizer (Training set only)
    tokenizer = TokenizerSchemeOne()
    tokenizer.fit(X_train)
    
    # 3. Transform all splits
    X_train_tokenized = tokenizer.transform(X_train)
    X_val_tokenized = tokenizer.transform(X_val)
    X_test_tokenized = tokenizer.transform(X_test)
    
    # 4. Wrap in PyTorch Dataset
    train_dataset = CreditCardDataset(X_train_tokenized, y_train)
    
    # Output crucial information for Role B
    print(" Data Preprocessing & Tokenisation Completed!")
    print("\n Attention Role B - Vocab Sizes for Categorical Features:")
    for col, size in tokenizer.vocab_sizes.items():
        print(f" - {col}: {size}")
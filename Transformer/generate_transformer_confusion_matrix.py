"""
Generate confusion-matrix counts for the final B1-4 Transformer on the full
15% hold-out test set.

This script loads the saved final B1-4 checkpoint and evaluates it on the same
test split used in final_retrain_transformer.py. It does not retrain the model.

Outputs:
- transformer_confusion_matrix_full_test.csv
"""

from pathlib import Path
import sys

import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix

try:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except Exception:
    pass


ROOT = Path(__file__).resolve().parent

TRANSFORMER_DIR = ROOT / "_unzipped" / "transformer" / "test_cleaned"
if not TRANSFORMER_DIR.exists():
    TRANSFORMER_DIR = Path.cwd()

sys.path.insert(0, str(TRANSFORMER_DIR))

from data_preprocessing import (  # noqa: E402
    load_and_split_data,
    TokenizerSchemeOne,
    CreditCardDataset,
    CONTINUOUS_COLS,
)
from model import build_model  # noqa: E402


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128
THRESHOLD = 0.5

DATA_PATH = TRANSFORMER_DIR / "cleaned_credit_card_data.csv"
CKPT_PATH = TRANSFORMER_DIR / "results" / "final_retrain_transformer" / "final_model_B1-4.pt"
OUT_DIR = TRANSFORMER_DIR / "results" / "final_retrain_transformer"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data(str(DATA_PATH))

    X_train_final = pd.concat([X_train, X_val], axis=0).reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    tokenizer = TokenizerSchemeOne()
    tokenizer.fit(X_train_final)

    X_test_tok = tokenizer.transform(X_test)
    test_ds = CreditCardDataset(X_test_tok, y_test)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Hold-out test set size: {len(test_ds)}")
    print(f"Actual default cases: {int(y_test.sum())}")
    print(f"Actual non-default cases: {int((1 - y_test).sum())}")

    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)

    model = build_model(
        variant="B1-4",
        vocab_sizes=ckpt["vocab_sizes"],
        num_cont=len(CONTINUOUS_COLS),
        d_model=ckpt["config"].get("d_model", 64),
        num_heads=ckpt["config"].get("num_heads", 4),
        d_ff=ckpt["config"].get("d_ff", 128),
        dropout=ckpt["config"].get("dropout", 0.1),
        num_layers_override=ckpt["config"].get("num_layers_override", None),
    ).to(DEVICE)

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    y_true_all = []
    y_pred_all = []

    with torch.no_grad():
        for batch_x, labels in test_loader:
            x_cat = batch_x["cat"].to(DEVICE)
            x_cont = batch_x["cont"].to(DEVICE)

            logits = model(x_cat, x_cont)
            probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
            preds = (probs >= THRESHOLD).astype(int)

            y_pred_all.extend(preds.tolist())
            y_true_all.extend(labels.numpy().astype(int).reshape(-1).tolist())

    tn, fp, fn, tp = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1]).ravel()

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0

    cm_df = pd.DataFrame([{
        "model": "Final B1-4 Transformer",
        "threshold": THRESHOLD,
        "test_size": len(y_true_all),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "precision_default_1": precision,
        "recall_default_1": recall,
        "f1_default_1": f1,
    }])

    out_path = OUT_DIR / "transformer_confusion_matrix_full_test.csv"
    cm_df.to_csv(out_path, index=False)

    print("\nConfusion matrix counts, Default (1) as positive class:")
    print(cm_df.to_string(index=False))
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()

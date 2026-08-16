# Patience Experiment

Source files:

- `patience=10_history.csv`
- `patience=15_history.csv`
- `patience=5_history.csv`
- `patience=7_history.csv`
- `patience_results.csv`

Charts:

- `patience_best_val_auc_bar.png`
- `patience_best_val_f1_bar.png`
- `patience_val_auc_curve.png`

### Result Table

| Setting | Best Validation AUC | Best Validation F1 | Test AUC | Test F1 | Accuracy | Precision | Recall | Best Epoch | Stopping Epoch | Total Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.778061 | 0.530035 | 0.778435 | 0.537093 | 0.762889 | 0.47288 | 0.621486 | 19 | 24 | 152.2094 |
| 7 | 0.778061 | 0.530035 | 0.778435 | 0.537093 | 0.762889 | 0.47288 | 0.621486 | 19 | 26 | 164.3423 |
| 10 | 0.778061 | 0.530035 | 0.778435 | 0.537093 | 0.762889 | 0.47288 | 0.621486 | 19 | 29 | 189.959 |
| 15 | 0.778061 | 0.530035 | 0.778435 | 0.537093 | 0.762889 | 0.47288 | 0.621486 | 19 | 34 | 250.1503 |

### Conclusion

- `5`:, Best Val AUC = 0.778061, Best Val F1 = 0.530035
- `7`:, Best Val AUC = 0.778061, Best Val F1 = 0.530035
- `10`:, Best Val AUC = 0.778061, Best Val F1 = 0.530035
- `15`:, Best Val AUC = 0.778061, Best Val F1 = 0.530035

Analysis:

- Validation AUC and validation F1 are fully tied at 4 decimal places across all settings, so the default setting `10` is retained.
- The validation AUC curve can be used to compare convergence speed and stability across settings.

Selected `10` as the recommended setting because both validation AUC and validation F1 are tied at 4 decimal places, so the default setting is retained.

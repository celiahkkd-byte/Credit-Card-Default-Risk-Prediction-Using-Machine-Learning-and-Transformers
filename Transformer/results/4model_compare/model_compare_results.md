# Model Compare Experiment

Source files:

- `B1-1_history.csv`
- `B1-2_history.csv`
- `B1-3_history.csv`
- `B1-4_history.csv`
- `B1-5_history.csv`
- `B1-6_history.csv`
- `model_compare_results.csv`

Charts:

- `model_compare_test_auc_bar.png`
- `model_compare_test_f1_bar.png`
- `model_compare_val_auc_bar.png`
- `model_compare_val_auc_curve.png`
- `model_compare_val_f1_bar.png`

### Result Table

| Model | Best Validation AUC | Best Validation F1 | Test AUC | Test F1 | Accuracy | Precision | Recall | Best Epoch | Stopping Epoch | Total Time (s) | Run Timestamp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B1-1 | 0.776602 | 0.521277 | 0.775463 | 0.5163 | 0.716444 | 0.414738 | 0.683735 | 14 | 24 | 157.7139 | 2026-04-22T09:39:36 |
| B1-2 | 0.778061 | 0.530035 | 0.778435 | 0.537093 | 0.762889 | 0.47288 | 0.621486 | 19 | 29 | 205.0262 | 2026-04-22T09:44:08 |
| B1-3 | 0.778905 | 0.532265 | 0.777975 | 0.540613 | 0.77 | 0.484487 | 0.611446 | 21 | 31 | 475.8513 | 2026-04-22T09:47:33 |
| B1-4 | 0.779298 | 0.528827 | 0.780027 | 0.525903 | 0.731556 | 0.431701 | 0.672691 | 12 | 22 | 359.9696 | 2026-04-22T09:55:29 |
| B1-5 | 0.777519 | 0.530733 | 0.782653 | 0.537225 | 0.756889 | 0.464181 | 0.63755 | 15 | 25 | 356.4594 | 2026-04-22T10:01:29 |
| B1-6 | 0.779035 | 0.527297 | 0.783393 | 0.540114 | 0.766889 | 0.479377 | 0.618474 | 21 | 31 | 311.0712 | 2026-04-22T10:07:25 |

### Conclusion

- `B1-1`:, Best Val AUC = 0.776602, Best Val F1 = 0.521277
- `B1-2`:, Best Val AUC = 0.778061, Best Val F1 = 0.530035
- `B1-3`:, Best Val AUC = 0.778905, Best Val F1 = 0.532265 **(best val_f1)**
- `B1-4`:, Best Val AUC = 0.779298, Best Val F1 = 0.528827 **(best val_auc)**
- `B1-5`:, Best Val AUC = 0.777519, Best Val F1 = 0.530733
- `B1-6`:, Best Val AUC = 0.779035, Best Val F1 = 0.527297

Analysis:

- Highest validation AUC: `B1-4` (0.779298).
- Highest validation F1: `B1-3` (0.532265).
- The validation AUC curve can be used to compare convergence speed and stability across settings.

Selected `B1-4` as the recommended model (primary selection metric: validation AUC).

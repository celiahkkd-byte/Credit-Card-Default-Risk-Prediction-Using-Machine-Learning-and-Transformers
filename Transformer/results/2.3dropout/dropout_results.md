# Dropout Experiment

Source files:

- `dropout=0.0_history.csv`
- `dropout=0.1_history.csv`
- `dropout=0.3_history.csv`
- `dropout_results.csv`

Charts:

- `dropout_best_val_auc_bar.png`
- `dropout_best_val_f1_bar.png`
- `dropout_train_loss_curve.png`
- `dropout_val_loss_curve.png`

### Result Table

| Setting | Best Validation AUC | Best Validation F1 | Test AUC | Test F1 | Accuracy | Precision | Recall | Best Epoch | Stopping Epoch | Total Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.773742 | 0.517256 | 0.778439 | 0.531145 | 0.752444 | 0.457246 | 0.633534 | 14 | 24 | 138.9707 |
| 0.1 | 0.77649 | 0.529512 | 0.778126 | 0.52685 | 0.751333 | 0.455077 | 0.625502 | 17 | 27 | 209.2624 |
| 0.3 | 0.774318 | 0.533023 | 0.780787 | 0.540416 | 0.778889 | 0.500428 | 0.587349 | 30 | 40 | 319.8834 |

### Conclusion

- `0`:, Best Val AUC = 0.773742, Best Val F1 = 0.517256
- `0.1`:, Best Val AUC = 0.77649, Best Val F1 = 0.529512 **(best val_auc)**
- `0.3`:, Best Val AUC = 0.774318, Best Val F1 = 0.533023 **(best val_f1)**

Analysis:

- Highest validation AUC: `0.1` (0.77649).
- Highest validation F1: `0.3` (0.533023).
- The training loss curve shows how quickly each setting fits the training data.
- The validation loss curve helps inspect overfitting or underfitting behaviour.

Selected `0.1` as the recommended setting.

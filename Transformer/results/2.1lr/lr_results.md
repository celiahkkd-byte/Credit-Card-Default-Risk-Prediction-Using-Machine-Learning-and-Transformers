# Learning Rate Experiment

Source files:

- `lr=1e-2_history.csv`
- `lr=1e-3_history.csv`
- `lr=1e-4_history.csv`
- `lr=5e-3_history.csv`
- `lr=5e-4_history.csv`
- `lr_results.csv`

Charts:

- `lr_best_val_auc_bar.png`
- `lr_best_val_f1_bar.png`
- `lr_val_auc_curve.png`

### Result Table

| Setting | Best Validation AUC | Best Validation F1 | Test AUC | Test F1 | Accuracy | Precision | Recall | Best Epoch | Stopping Epoch | Total Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1e-2 | 0.754544 | 0.516926 | 0.746514 | 0.518186 | 0.761556 | 0.468725 | 0.579317 | 25 | 35 | 281.9072 |
| 5e-3 | 0.756978 | 0.506751 | 0.749139 | 0.516244 | 0.758444 | 0.463629 | 0.582329 | 7 | 17 | 135.0341 |
| 1e-3 | 0.769225 | 0.527281 | 0.780122 | 0.524096 | 0.754222 | 0.458584 | 0.611446 | 22 | 32 | 253.8771 |
| 5e-4 | 0.77649 | 0.529512 | 0.778126 | 0.52685 | 0.751333 | 0.455077 | 0.625502 | 17 | 27 | 218.1727 |
| 1e-4 | 0.776346 | 0.536496 | 0.776308 | 0.541797 | 0.772222 | 0.488316 | 0.608434 | 22 | 32 | 269.9513 |

### Conclusion

- `1e-2`:, Best Val AUC = 0.754544, Best Val F1 = 0.516926
- `5e-3`:, Best Val AUC = 0.756978, Best Val F1 = 0.506751
- `1e-3`:, Best Val AUC = 0.769225, Best Val F1 = 0.527281
- `5e-4`:, Best Val AUC = 0.77649, Best Val F1 = 0.529512 **(best val_auc)**
- `1e-4`:, Best Val AUC = 0.776346, Best Val F1 = 0.536496 **(best val_f1)**

Analysis:

- Highest validation AUC: `5e-4` (0.77649).
- Highest validation F1: `1e-4` (0.536496).
- The validation AUC curve can be used to compare convergence speed and stability across settings.

Selected `5e-4` as the recommended setting.

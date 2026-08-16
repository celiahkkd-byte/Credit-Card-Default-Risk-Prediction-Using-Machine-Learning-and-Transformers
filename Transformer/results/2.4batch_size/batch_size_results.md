# Batch Size Experiment

Source files:

- `batch_size=128_history.csv`
- `batch_size=32_history.csv`
- `batch_size=64_history.csv`
- `batch_size_results.csv`

Charts:

- `batch_size_best_val_auc_bar.png`
- `batch_size_best_val_f1_bar.png`
- `batch_size_val_auc_curve.png`

### Result Table

| Setting | Best Validation AUC | Best Validation F1 | Test AUC | Test F1 | Accuracy | Precision | Recall | Best Epoch | Stopping Epoch | Total Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.775774 | 0.530721 | 0.781053 | 0.535965 | 0.764889 | 0.475857 | 0.613454 | 21 | 31 | 296.0736 |
| 64 | 0.77649 | 0.529512 | 0.778126 | 0.52685 | 0.751333 | 0.455077 | 0.625502 | 17 | 27 | 199.4329 |
| 128 | 0.778061 | 0.530035 | 0.778435 | 0.537093 | 0.762889 | 0.47288 | 0.621486 | 19 | 29 | 190.5654 |

### Conclusion

- `32`:, Best Val AUC = 0.775774, Best Val F1 = 0.530721 **(best val_f1)**
- `64`:, Best Val AUC = 0.77649, Best Val F1 = 0.529512
- `128`:, Best Val AUC = 0.778061, Best Val F1 = 0.530035 **(best val_auc)**

Analysis:

- Highest validation AUC: `128` (0.778061).
- Highest validation F1: `32` (0.530721).
- The validation AUC curve can be used to compare convergence speed and stability across settings.

Selected `128` as the recommended setting.

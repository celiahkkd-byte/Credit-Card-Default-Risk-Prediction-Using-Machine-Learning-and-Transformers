# Loss Function Experiment

Source files:

- `bce_history.csv`
- `loss_results.csv`
- `weighted_bce_history.csv`

Charts:

- `loss_best_val_auc_bar.png`
- `loss_best_val_f1_bar.png`

### Result Table

| Setting | Best Validation AUC | Best Validation F1 | Test AUC | Test F1 | Accuracy | Precision | Recall | Best Epoch | Stopping Epoch | Total Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BCE | 0.776544 | 0.439486 | 0.781511 | 0.4476 | 0.818444 | 0.6853 | 0.332329 | 10 | 20 | 143.5455 |
| Weighted BCE | 0.77649 | 0.529512 | 0.778126 | 0.52685 | 0.751333 | 0.455077 | 0.625502 | 17 | 27 | 204.4088 |

### Conclusion

- `BCE`:, Best Val AUC = 0.776544, Best Val F1 = 0.439486 **(best val_auc)**
- `Weighted BCE`:, Best Val AUC = 0.77649, Best Val F1 = 0.529512 **(best val_f1)** **(selected by tie-break)**

Analysis:

- Raw highest validation AUC: `BCE` (0.776544).
- Validation AUC is effectively tied at 4 decimal places (0.7765) between `BCE`, `Weighted BCE`; validation F1 is therefore used as the tie-breaker.
- Highest validation F1: `Weighted BCE` (0.529512).

Selected `Weighted BCE` as the recommended setting because validation AUC is tied at 4 decimal places, so validation F1 is used as the tie-breaker.

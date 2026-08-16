# Seed Stability Experiment

Source files:

- `seed=123_history.csv`
- `seed=42_history.csv`
- `seed=999_history.csv`
- `seed_results.csv`

Charts:

- `seed_test_auc_bar.png`
- `seed_test_f1_bar.png`

### Result Table

| Setting | Best Validation AUC | Best Validation F1 | Test AUC | Test F1 | Accuracy | Precision | Recall | Best Epoch | Stopping Epoch | Avg Epoch Time (s) | Total Time (s) | Run Timestamp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 42 | 0.778061 | 0.530035 | 0.778435 | 0.537093 | 0.762889 | 0.47288 | 0.621486 | 19 | 29 | 5.963 | 175.052 | 2026-04-22T02:41:12 |
| 123 | 0.779413 | 0.53345 | 0.782863 | 0.539724 | 0.763111 | 0.473485 | 0.62751 | 45 | 50 | 6.0698 | 304.3202 | 2026-04-22T02:44:07 |
| 999 | 0.778956 | 0.535881 | 0.781223 | 0.537452 | 0.757111 | 0.464521 | 0.63755 | 39 | 49 | 6.2691 | 308.1807 | 2026-04-22T02:49:11 |

### Conclusion

- `42`:, Best Val AUC = 0.778061, Best Val F1 = 0.530035, Test AUC = 0.778435, Test F1 = 0.537093
- `123`:, Best Val AUC = 0.779413, Best Val F1 = 0.53345, Test AUC = 0.782863, Test F1 = 0.539724 **(best val_auc)** **(best test_auc)** **(best test_f1)**
- `999`:, Best Val AUC = 0.778956, Best Val F1 = 0.535881, Test AUC = 0.781223, Test F1 = 0.537452 **(best val_f1)**

Analysis:

- Highest validation AUC: `123` (0.779413).
- Highest validation F1: `999` (0.535881).
- Highest test AUC: `123` (0.782863).
- Highest test F1: `123` (0.539724).
- The test AUC bar chart summarizes final ranking performance on unseen data.
- The test F1 bar chart summarizes threshold-based classification balance.

The seed-to-seed test AUC variation is small (std = 0.001828), suggesting stable training under the fixed configuration.

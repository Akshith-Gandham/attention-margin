# Frozen pooling and cross-strength transfer

Off-diagonal SA2 trained at medium or strong correlation. Each cell averages three fresh development seeds. The contextual layer stays frozen while a new, equally regularized linear head is fitted on each set of pooled training features.

| Train correlation | Dev correlation | Original model | Refit with original weights | Uniform pool | Learned pair pool | Oracle pair pool | Learned exact pair recovery |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.750 | 0.500 | 64.9% | 64.3% | 66.7% | 61.8% | 99.6% | 16.4% |
| 0.750 | 0.750 | 69.9% | 69.9% | 72.2% | 73.7% | 99.9% | 45.1% |
| 0.750 | 0.941 | 73.3% | 73.5% | 76.2% | 84.3% | 99.9% | 69.2% |
| 0.941 | 0.500 | 66.6% | 66.3% | 66.4% | 62.5% | 95.8% | 16.1% |
| 0.941 | 0.750 | 75.2% | 75.5% | 76.7% | 76.1% | 98.8% | 47.4% |
| 0.941 | 0.941 | 80.1% | 81.4% | 83.3% | 86.7% | 99.9% | 72.9% |

Accuracy is shown in all model columns. The learned pair maximizes the symmetric contextual query–key score over distinct positions. The oracle uses the known planted positions and provides a diagnostic reference for this readout. Training and development examples are disjoint. The same development seed and tokens are used for all readout comparisons within a setting.

[Per-seed results and log loss](frozen-pooling.json) · [Runner](../frozen_pooling.py)

## Interpretation

At strong train and development correlation, explicit pooling of the pair picked by the frozen query–key scores reached 86.7% accuracy. Refitting the same linear head with the original attention weights reached 81.4%, and uniform pooling reached 83.3%. The known planted positions supported 99.9% accuracy on the same frozen representations, leaving the identity of the selected pair as a concrete remaining gap.

Hard pair pooling became worse than uniform pooling for both training strengths at development correlation 0.5, where exact learned pair recovery fell to about 16%. Its advantage is conditional on pair confidence. The next comparison is a development-calibrated mix of learned pair and uniform pooling, evaluated on new seeds held back from calibration.

# Mutual agreement and coherent decoys

Eight fresh seeds at each training strength. Both gates use calibration examples without decoys, and both are evaluated on paired control and decoy versions of fresh examples. The decoy correlates the keys of two existing non-planted tokens, with correlation 0.941. The number of tokens, planted pair, labels, and value coordinates are identical in each pair.

| Train correlation | Eval correlation | Condition | Uniform accuracy | Hard pair | Gap gate | Mutual gate | Constant mix | Planted pair selected | Decoy pair selected |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.750 | 0.350 | control | 63.1% | 57.3% | 59.6% | 61.6% | 61.2% | 6.6% | — |
| 0.750 | 0.350 | decoy | 61.0% | 52.4% | 53.4% | 56.9% | 56.8% | 2.5% | 74.2% |
| 0.750 | 0.500 | control | 66.5% | 61.8% | 64.0% | 65.9% | 65.5% | 16.7% | — |
| 0.750 | 0.500 | decoy | 64.4% | 54.4% | 55.7% | 59.8% | 59.7% | 7.0% | 71.8% |
| 0.750 | 0.750 | control | 73.4% | 74.4% | 76.1% | 77.9% | 77.7% | 45.3% | — |
| 0.750 | 0.750 | decoy | 71.0% | 61.8% | 63.2% | 67.7% | 67.7% | 23.2% | 62.4% |
| 0.750 | 0.941 | control | 77.5% | 85.4% | 86.6% | 88.1% | 87.9% | 70.2% | — |
| 0.750 | 0.941 | decoy | 75.2% | 70.8% | 72.0% | 76.4% | 76.3% | 41.4% | 49.8% |
| 0.941 | 0.350 | control | 61.8% | 57.2% | 57.9% | 61.5% | 61.5% | 5.3% | — |
| 0.941 | 0.350 | decoy | 58.9% | 52.2% | 52.6% | 56.2% | 56.2% | 1.6% | 80.7% |
| 0.941 | 0.500 | control | 66.9% | 62.0% | 63.1% | 67.1% | 67.1% | 15.7% | — |
| 0.941 | 0.500 | decoy | 63.5% | 54.2% | 54.6% | 59.6% | 59.6% | 5.4% | 78.5% |
| 0.941 | 0.750 | control | 77.2% | 75.4% | 76.5% | 80.4% | 80.4% | 47.1% | — |
| 0.941 | 0.750 | decoy | 72.8% | 61.1% | 61.7% | 69.1% | 69.1% | 20.4% | 68.6% |
| 0.941 | 0.941 | control | 84.1% | 87.0% | 87.8% | 90.7% | 90.7% | 73.5% | — |
| 0.941 | 0.941 | decoy | 79.0% | 70.3% | 71.0% | 78.4% | 78.4% | 39.2% | 54.6% |

## Interpretation

At strong train and evaluation correlation, the coherent decoy reduced planted-pair recovery from 73.5% to 39.2% and was itself picked in 54.6% of examples. Mutual agreement rose from 93.5% to 98.7% even as hard-pair accuracy fell from 87.0% to 70.3%. Agreement measures how consistently the model identifies a pair, and it is unreliable as evidence that the pair carries the label.

The apparent gain from mutual gating largely came from mixing the two readouts. All eight strong-training seeds chose 75% pair weight regardless of agreement, exactly matching the calibrated constant blend. At medium training strength, five seeds used agreement, but at the strongest evaluation strength it improved accuracy over constant mixing by only 0.18 percentage points in the control and 0.04 points with the decoy.

[Per-seed results, agreement rates, and log loss](pair-decoys.json) · [Runner](../pair_decoys.py)

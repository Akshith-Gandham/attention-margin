# Predictive cues and decoy-aware training

Two training strengths, four fresh seeds per setting, and identical held-out examples across training arms. The cue is a class-independent shift of one coordinate on the two predictive tokens. It identifies where to look without encoding the label directly. Both models train with all four cue strengths sampled per sequence. The decoy-trained arm sees a coherent decoy in every training sequence, and the clean-trained arm sees none.

| Planted correlation | Cue shift | Decoy at evaluation | Original accuracy, clean training | Original accuracy, decoy training | Hard pair accuracy, clean training | Hard pair accuracy, decoy training | Pair recovery, clean training | Pair recovery, decoy training |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.750 | 0 | no | 63.8% | 62.8% | 75.4% | 68.0% | 48.1% | 31.6% |
| 0.750 | 0 | yes | 62.7% | 62.3% | 64.7% | 62.6% | 27.2% | 21.6% |
| 0.750 | 0.5 | no | 69.1% | 67.1% | 76.0% | 68.9% | 49.4% | 33.5% |
| 0.750 | 0.5 | yes | 67.9% | 66.3% | 65.3% | 63.3% | 28.5% | 23.2% |
| 0.750 | 1.5 | no | 81.9% | 79.1% | 81.8% | 75.8% | 61.0% | 47.4% |
| 0.750 | 1.5 | yes | 80.5% | 78.5% | 70.3% | 69.8% | 38.6% | 35.7% |
| 0.750 | 3 | no | 96.1% | 94.3% | 93.2% | 90.4% | 85.5% | 79.8% |
| 0.750 | 3 | yes | 95.7% | 94.0% | 83.6% | 85.3% | 66.4% | 69.3% |
| 0.941 | 0 | no | 68.2% | 68.1% | 87.1% | 81.6% | 74.5% | 63.1% |
| 0.941 | 0 | yes | 66.4% | 66.8% | 72.4% | 70.8% | 45.3% | 41.4% |
| 0.941 | 0.5 | no | 74.3% | 73.1% | 87.3% | 82.0% | 75.1% | 64.5% |
| 0.941 | 0.5 | yes | 72.3% | 72.3% | 72.8% | 71.3% | 46.3% | 42.5% |
| 0.941 | 1.5 | no | 87.0% | 84.7% | 89.8% | 85.9% | 80.1% | 72.1% |
| 0.941 | 1.5 | yes | 84.8% | 84.0% | 76.0% | 75.3% | 52.5% | 50.6% |
| 0.941 | 3 | no | 97.7% | 96.6% | 95.8% | 93.8% | 91.8% | 88.4% |
| 0.941 | 3 | yes | 96.8% | 96.2% | 84.9% | 86.2% | 70.2% | 71.8% |

[Per-seed accuracy, log loss, cue reference, and decoy selections](cue-training.json) · [Runner](../cue_training.py)

## Interpretation

With decoys present at strong planted correlation, the clean-trained model's original readout rose from **66.4% to 96.8% accuracy** as the cue went from 0 to 3. Its hard pair readout rose from 72.4% to 84.9%. With the strong cue, the original readout can use the cue without the hard pair rule recovering both planted positions.

Training with decoys did not consistently improve decoy outcomes. It raised strong-cue hard-pair accuracy from 84.9% to 86.2% at strong planted correlation, while reducing the original readout from 96.8% to 96.2%. Without a cue, the comparison for hard pair pooling went from 72.4% to 70.8%. Treat the small gains descriptively at four seeds. The next clean control is a token-local model using the same cue and compute budget. A cue may solve the task without contextual interaction.

# Confidence-gated pair pooling and fresh-seed replication

Eight new model seeds at each of two training strengths. Per model, the gate was calibrated on 1,024 independent examples at each of three strengths, then evaluated once on 2,048 fresh examples per strength. The gate blends the two frozen linear-head logits using the normalized gap between the best and second-best learned pair scores.

| Train correlation | Eval correlation | Uniform accuracy / loss | Hard pair accuracy / loss | Gate accuracy / loss | Mean pair weight |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.750 | 0.500 | 65.5% / 0.737 | 61.5% / 0.688 | 64.5% / 0.677 | 65.0% |
| 0.750 | 0.750 | 72.2% / 0.602 | 73.4% / 0.509 | 75.6% / 0.496 | 72.3% |
| 0.750 | 0.941 | 76.6% / 0.510 | 83.9% / 0.338 | 85.1% / 0.329 | 81.3% |
| 0.941 | 0.500 | 66.7% / 1.037 | 61.6% / 0.694 | 62.9% / 0.713 | 88.7% |
| 0.941 | 0.750 | 77.2% / 0.683 | 75.1% / 0.462 | 76.3% / 0.465 | 91.5% |
| 0.941 | 0.941 | 83.7% / 0.469 | 86.9% / 0.253 | 87.6% / 0.253 | 95.1% |

[Per-seed metrics](confidence-gate.json) · [Runner](../confidence_gate.py)

## Interpretation

The eight-seed replication recovered the strong-versus-weak split in accuracy. At the strongest evaluation correlation, hard pair pooling beat uniform pooling in all eight seeds at both training strengths. At the weakest correlation, uniform pooling beat hard pair pooling in all eight seeds at both strengths.

The confidence gate improved log loss over uniform pooling in all 48 paired evaluations. Its accuracy improved on uniform pooling at strong correlation, but remained below uniform at weak correlation. Training at the strongest correlation left the gate relying on the pair head heavily even at the weakest evaluation strength (88.7% mean weight), where its log loss of 0.713 was slightly worse than the hard pair head's 0.694. The score gap is therefore insufficient as a stand-alone indicator that pair pooling will improve accuracy under a shift in relation strength.

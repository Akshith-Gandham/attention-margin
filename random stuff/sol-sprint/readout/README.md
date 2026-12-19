# Sol sprint readout

## Synthetic development controls

Means over three seeds per task. Uniform pooling gives the two planted tokens 2/24 of the mass.

| Task | Arm | Log loss ↓ | Accuracy ↑ | Planted mass |
| --- | --- | ---: | ---: | ---: |
| local | M1 | 0.655 | 64.0% | 8.3% |
| local | M2 | 0.336 | 91.3% | 61.5% |
| local | SA2 | 0.211 | 97.1% | 29.0% |
| local | broadcast | 0.344 | 89.5% | 35.1% |
| local | Planted-token oracle | — | 100.0% | — |
| relational | M1 | 0.654 | 64.0% | 8.3% |
| relational | M2 | 0.659 | 61.1% | 8.3% |
| relational | SA2 | 0.787 | 61.8% | 8.3% |
| relational | broadcast | 0.766 | 63.6% | 8.1% |
| relational | Planted-token oracle | — | 100.0% | — |

| Task | Seed | M1 log loss | M2 log loss / mass | SA2 log loss / mass | Broadcast log loss / mass |
| --- | ---: | ---: | ---: | ---: | ---: |
| local | 0 | 0.652 | 0.266 / 76.1% | 0.210 / 33.0% | 0.373 / 41.1% |
| local | 1 | 0.649 | 0.279 / 73.6% | 0.162 / 30.1% | 0.330 / 37.2% |
| local | 2 | 0.663 | 0.462 / 34.7% | 0.259 / 24.0% | 0.329 / 27.0% |
| relational | 0 | 0.651 | 0.659 / 8.2% | 0.808 / 8.2% | 0.763 / 8.1% |
| relational | 1 | 0.649 | 0.653 / 8.3% | 0.775 / 8.3% | 0.748 / 8.1% |
| relational | 2 | 0.663 | 0.666 / 8.3% | 0.778 / 8.4% | 0.788 / 8.1% |

## Stage 4a held-out comparison

The once-only held-out scorecard used ten refit seeds per arm and cell. Positive gaps favor SA2; intervals are the registered 99% sentence-bootstrap intervals. P-4a1 missed (1/3; two required), P-4a2 held (3/3), and P-4a3 missed (0/3; two required). The depth-rescue direction is closed by its preregistered rule. Broadcast comparisons do not establish equivalence. See the [numeric scorecard](stage4a-test-score.json) and [full interpretation](../../../docs/SOL_SPRINT_STATUS.md#stage-4a-held-out-score--registered-decision).

![Held-out paired log-loss gaps and 99% intervals across the three confirmatory cells.](../../../charts/stage4a-test.png)

## Stage 4a development diagnostics

These are means over three development seeds, not confirmatory evidence. Loss is measured on the same 64-distractor settings with isolated versus coherent foreign tokens.

![Coherent-minus-isolated loss and native-mass changes for the three text settings.](../../../charts/stage4a-diagnostic.png)

| Encoder and dataset | Arm | Isolated → coherent loss | Isolated → coherent native mass |
| --- | --- | ---: | ---: |
| MiniLM · SST-2 | M1 | 0.582 → 1.215 | 13.7% → 13.7% |
| MiniLM · SST-2 | M2 | 0.585 → 1.354 | 14.1% → 12.5% |
| MiniLM · SST-2 | SA2 | 0.578 → 1.588 | 14.1% → 12.8% |
| MiniLM · SST-2 | Broadcast | 0.569 → 2.366 | 14.2% → 12.0% |
| FinBERT · SST-2 | M1 | 0.550 → 1.225 | 13.7% → 13.7% |
| FinBERT · SST-2 | M2 | 0.554 → 1.273 | 14.4% → 11.0% |
| FinBERT · SST-2 | SA2 | 0.510 → 1.921 | 15.7% → 10.4% |
| FinBERT · SST-2 | Broadcast | 0.496 → 1.843 | 14.7% → 9.8% |
| FinBERT · Twitter Finance | M1 | 0.434 → 1.073 | 24.2% → 24.2% |
| FinBERT · Twitter Finance | M2 | 0.438 → 1.080 | 24.7% → 22.9% |
| FinBERT · Twitter Finance | SA2 | 0.443 → 1.196 | 24.2% → 24.0% |
| FinBERT · Twitter Finance | Broadcast | 0.426 → 1.552 | 23.6% → 23.6% |

Coherent distractors raised loss for every arm in every setting. Contextual arms frequently took a larger loss increase than M2, and SA2's native-pooling-only loss also rose under coherent blocks. This is consistent with contextual mixing adding a vulnerability beyond the final attention mass alone, but the single development seed is only a mechanism clue. [Original numeric scorecard](stage4a-diagnostic-score.json).

## What the synthetic data show

On the local-signal task, SA2 had lower log loss than M2 and broadcast in all three seeds. SA2 placed less final pooling mass on the planted tokens than M2 in all three seeds. The final pooling weights alone therefore miss part of the story, since contextual mixing can move information between tokens before pooling.

On the relational task, none of the learned arms beat mean pooling in log loss in any seed. Final planted-token mass stayed near uniform. As a development-only check on the same 6,144 examples, a fixed selector chose the unordered token pair with the highest cosine similarity over the 31 key coordinates and classified using the sign of the sum of their value coordinates. It recovered the planted pair and the label in every example. This uses knowledge of how the task was built. The contrast establishes that the planted relation is recoverable under this design and that these training runs failed to recover it.

The six Sol outputs share clean source commit `1d7e4a4`. These are three-seed development controls.

[Follow-up on fresh seeds: disabling self-links improves partner matching](relational-followup.md).

[Frozen-layer pooling and transfer across relation strengths](frozen-pooling.md).

[Confidence-gated pooling and eight-seed replication](confidence-gate.md).

[Mutual-agreement gating and coherent decoy results](pair-decoys.md).

[Predictive-cue and decoy-aware training results](cue-training.md).

[Token-local control and 24-to-48-token transfer](cue-length-controls.md).

[Completed Stage 4a development tuning readout](stage4a-development.md).

[One-cued-token intervention results](anchor-interventions.md).

[Longer training and similarity initialization](anchor-initialization.md).

[Three adaptive initialization experiments](adaptive-initialization.md).

[Three adaptive experiments on covariance mismatch](covariance-mismatch.md).

![Synthetic test accuracy across shifts and adaptation methods.](../../../charts/covariance-adaptation.png)

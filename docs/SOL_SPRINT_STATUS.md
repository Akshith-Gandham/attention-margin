# Sol sprint status and latest findings

Status captured **2026-12-19 00:25 UTC** from Sol with `squeue` and `sacct`. Slurm states can change after this snapshot. The [sprint runbook](../random%20stuff/sol-sprint/) has the commands and publisher details.

## Running work

| Work | Job | State at check | Next event |
| --- | ---: | --- | --- |
| Stage 4a development array | 4588687 | 24/24 complete | Complete |
| Stage 4a development diagnostic | 4588689 | 24/24 complete | Scorecard complete |
| Stage 4a held-out array | 4588688 | 22/24 complete; 2 running | Score job 4588690 is waiting on the array |
| Stage 2A selectability array | 4586434 | 3/9 complete; 6 running | Score job 4586435 is waiting on the array |

No test task was pending for resources at the check. The two active Stage 4a test shards were 4588688_12 and 4588688_20. Stage 2A still has six CPU tasks running. The score jobs run after their dependency arrays finish.

The submitted source was clean commit `1d7e4a4`. The Sol results publisher waits until the full submitted job set is terminal, then pushes the whitelisted numeric outputs to [`random stuff/sol-sprint/sol-4586196/`](../random%20stuff/sol-sprint/). The publisher does not publish while unrelated jobs remain active.

## Stage 4a diagnostic, development split only

The complete diagnostic scorecard is archived at [`stage4a-diagnostic-score.json`](../random%20stuff/sol-sprint/readout/stage4a-diagnostic-score.json). It reports one trained seed per cell, so use this as descriptive mechanism evidence only. The registered held-out comparison remains unscored and untouched.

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

Coherent blocks increased loss for all arms across all three cells. SA2's loss rose by 1.010, 1.411, and 0.753 respectively; broadcast's rose by 1.797, 1.347, and 1.126. M2's increases were 0.769, 0.719, and 0.642. The observed decrease in native mass is not uniform, and loss can worsen without a corresponding mass change (for example M1). For SA2, masking foreign tokens only at final pooling does not erase the coherent-block penalty. Together these results suggest that contextualization and foreign-token values matter in addition to selection mass, but this single-seed diagnostic cannot identify a general mechanism.

![Coherent-minus-isolated loss and native-mass changes for the three text settings.](../charts/stage4a-diagnostic.png)

## Synthetic covariance adaptation · six follow-ups

Six exploratory runs used planted Gaussian tasks, fresh model seeds, and partner/cue interventions. They are separate from the registered text evaluation.

- **Unlabeled initialization:** identity or all-coordinate whitening matched coordinate-aware initialization without known key locations. [Round 1–3 readout](../random%20stuff/sol-sprint/readout/adaptive-initialization.md)
- **Shared distortion:** after a fixed rotation and anisotropic rescaling, input whitening improved moderate-signal accuracy from 59.9% to 88.9% in the tested setup. Sixteen unlabeled task sequences were close to the 4,096-sequence estimate.
- **Covariance mismatch:** wrong-orientation whitening reduced accuracy to 69.7% versus 84.2% with no whitening; matched covariance reached 90.7%. Shrinking the mismatched estimate toward isotropic made it approximately neutral. [Rounds 4–6 readout](../random%20stuff/sol-sprint/readout/covariance-mismatch.md)
- **Target adaptation:** four matched unlabeled target sequences recovered the tested gain; unrelated, same-distortion Gaussian sequences also worked in this constructed setup. At test time, whitening alone did not handle a new rotation; an orthogonal alignment recovered performance only when supplied paired examples. This paired-data assumption is stronger than unlabeled target access.
- **Controls:** breaking the partner key or moving the cue returned performance close to chance, including after whitening. Unnecessary adaptation could lower performance when no shift was present.

![Synthetic test accuracy for each adaptation method across no shift, scale change, and rotation.](../charts/covariance-adaptation.png)

These are small synthetic experiments, not evidence that real text embeddings or production models benefit from these procedures. The robust next question is when to adapt: test a label-free shift detector and stress paired alignment with noisy, partial, or incorrect correspondences before extending to another dataset.

## Next actions

1. Let jobs 4588688 and 4586434 finish; do not resubmit or alter their registered data.
2. Read Stage 4a's once-only held-out score alongside the diagnostic. Apply P-4a1–P-4a3 exactly as preregistered, then report whether broadcast matches SA2.
3. Read Stage 2A P-S1–P-S3 with solver errors and all null controls, and add its verdicts to the research log.
4. In the local synthetic line, test a shift detector before adaptation and quantify how alignment degrades with missing or incorrect pairs. Keep all runs paired and report the cue and partner controls.

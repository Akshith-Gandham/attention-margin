# Sol sprint status and latest findings

Status captured **2026-12-19 06:56 UTC** from Sol with `squeue` and `sacct`. The Stage 2A shards and scoring job are complete. The [sprint runbook](../random%20stuff/sol-sprint/) has the commands and publisher details.

## Work and state at closeout

| Work | Job | State at check | Next event |
| --- | ---: | --- | --- |
| Stage 4a development array | 4588687 | 24/24 complete | Complete |
| Stage 4a development diagnostic | 4588689 | 24/24 complete | Scorecard complete |
| Stage 4a held-out array | 4588688 | 24/24 complete | Score job 4588690 complete (32 s) |
| Stage 4a held-out score | 4588690 | Complete | `readout/stage4a-test-score.json` |
| Stage 4a diagnostic scoring | 4588691 | Complete | `readout/stage4a-diagnostic-score.json` (8 s) |
| Stage 2A original selectability array | 4586434 | Tasks 1, 2, 4, 5 complete; tasks 0, 3, 6, 7, 8 canceled during solver repair | Replaced E0 shards with dual-simplex jobs |
| Stage 2A E1/SST-2 retry | 4606343_0 | Complete (9 m 43 s); zero LP errors | Included in score job 4615976 |
| Stage 2A E2/SST-2 retry | 4606501_3 | Complete (1 h 50 m); zero LP errors | Included in score job 4615976 |
| Stage 2A E0 dual-simplex array | 4615975 | Tasks 6, 7, 8 complete (2:28, 0:20, 0:20); 1,000 samples per dataset, zero LP errors | Complete |
| Stage 2A score | 4615976 | Complete (4 s) | `runs/score-select.json`; archived by the Sol publisher |
| CPU/GPU placement pilot | 4586436/4586437 | Both complete | See compute pilot below |

E0 shards using `highs-ipm` made no progress for hours. A direct E0/FPB batch check (n=16, seed 11610) returned HiGHS internal status 4 for four of five real-token LPs. `highs-ds` solved those four with maximum constraint violation below 1e-7 and classified the fifth as infeasible. The same dual-simplex check completed within seconds on E0/TFN and E0/SST-2. The IPM E0 shards and their dependent score job were canceled; replacement array 4615975 completed all three datasets in 20 seconds to 2 minutes 28 seconds each, with 1,000 samples and zero LP errors per dataset. The Stage 2A runner now records `solver_method=highs-ds` in each result manifest. Existing E1/E2 shards used IPM and also report zero LP errors. Score job 4615976 completed in 4 seconds. The score and numeric shard outputs are in the [Sol run archive](../random%20stuff/sol-sprint/sol-4586196/). These LP workloads are CPU-bound; GPU VRAM does not accelerate them.

The submitted source was clean commit `1d7e4a4`. The Sol results publisher waits until the full submitted job set is terminal, then pushes the whitelisted numeric outputs to [`random stuff/sol-sprint/sol-4586196/`](../random%20stuff/sol-sprint/). The publisher does not publish while unrelated jobs remain active.

## Closeout verification (2026-12-19)

- The non-slow local suite passed: 27 tests, 1 slow test deselected. Ruff, mypy, and strict claim verification also passed; `verify_claims.py --strict` checked all 149 claims.
- Re-running `scripts/44_score_selectability.py` against the nine archived Stage 2A shard files reproduced `score-select.json` metrics and predictions exactly. Every saved condition has 100 batches and zero LP errors. This validates scoring and archive completeness, not the underlying LP results.
- No fresh LP rerun was attempted: this checkout has no Stage 2A embedding cache or raw inputs. The remaining compute is limited to targeted clean-source checks of E1 at $n_b=256$ and the FPB real-vs-G-iso transition, not another full grid.

## Other completed Sol work

The smoke check (4586428), dependency fetch/preparation (4586430/4586433), embedding cache tasks (4586431), and all six synthetic controls (4586429) completed successfully. The six synthetic controls and their limits are summarized below; they are development experiments, not the registered text test.

The one-cell MiniLM/FinBERT, k=64, SA2 placement pilot completed on CPU and CUDA. For its same two-epoch dev fit, CUDA took 25.9 seconds versus 57.9 seconds on CPU (about 2.2× faster); final losses differed by about 2.6×10⁻⁸. This supports using CUDA for this measured shape and confirms close numerical agreement for this pilot. It is a single configuration, so the speedup should not be generalized to every task size.

The one-seed smoke run also completed with finite values and monotone loss in its two cases. It is only a pipeline check and adds no evidence to the registered conclusions.

## Stage 4a diagnostic, development split only

The complete diagnostic scorecard is archived at [`stage4a-diagnostic-score.json`](../random%20stuff/sol-sprint/readout/stage4a-diagnostic-score.json). Each value is a mean over three trained development seeds per cell, without inferential intervals; use this as descriptive mechanism evidence only. The held-out score is separately archived at [`stage4a-test-score.json`](../random%20stuff/sol-sprint/readout/stage4a-test-score.json).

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

Coherent blocks increased loss for all arms across all three cells. SA2's loss rose by 1.010, 1.411, and 0.753 respectively; broadcast's rose by 1.797, 1.347, and 1.126. M2's increases were 0.769, 0.719, and 0.642. The observed decrease in native mass is not uniform, and loss can worsen without a corresponding mass change (for example M1). For SA2, masking foreign tokens only at final pooling does not erase the coherent-block penalty. These three-seed means suggest contextualization and foreign-token values matter in addition to selection mass, but do not identify a general mechanism.

## Stage 4a held-out score · registered decision

The score uses 10 refit seeds per arm and cell. Positive comparator-minus-SA2 gaps favor SA2; the intervals below are the registered 99% sentence-bootstrap intervals.

| Encoder and dataset | Distractors | M1 − SA2 | M2 − SA2 | Broadcast − SA2 |
| --- | ---: | ---: | ---: | ---: |
| MiniLM · SST-2 | 0 | -0.023 [-0.052, +0.005] | -0.043 [-0.066, -0.020] | -0.021 [-0.039, -0.005] |
| FinBERT · SST-2 | 0 | +0.021 [-0.007, +0.047] | -0.024 [-0.044, -0.005] | +0.002 [-0.010, +0.013] |
| FinBERT · Twitter Finance | 0 | +0.036 [+0.008, +0.064] | -0.031 [-0.053, -0.008] | +0.029 [+0.003, +0.055] |
| MiniLM · SST-2 | 64 | +0.010 [+0.001, +0.019] | +0.012 [-0.001, +0.024] | -0.011 [-0.025, +0.005] |
| FinBERT · SST-2 | 64 | +0.018 [-0.010, +0.045] | +0.012 [-0.016, +0.038] | +0.002 [-0.027, +0.031] |
| FinBERT · Twitter Finance | 64 | -0.001 [-0.012, +0.009] | +0.033 [+0.011, +0.054] | -0.007 [-0.029, +0.016] |

![Held-out paired loss differences with registered 99% intervals.](../charts/stage4a-test.png)

- **P-4a1 missed (1/3; 2 needed):** SA2 beat M2 with the interval above zero only for FinBERT/Twitter Finance at k=64. The registered depth-rescue kill rule fires; stop the depth-rescue direction and do not transfer that claim to Stage 2B/C.
- **P-4a2 held (3/3):** SA2's mean loss at k=64 was within 0.02 of M1 or better in each cell. This registered mean threshold does not show a significant difference in every cell.
- **P-4a3 missed (0/3; 2 needed):** at k=0, M2's mean loss was more than 0.02 below SA2 in all three cells; all three 99% intervals for M2−SA2 were below zero.
- At k=64, all broadcast-minus-SA2 means were within ±0.02 and all intervals crossed zero. This is inconclusive about equivalence because the intervals are wide; it does not support a unique pairwise-context benefit.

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

1. The Stage 2A score is interpreted in [RESULTS 10](../HYPOTHESES.md#results-10-2026-12-19-stage-2a-selectability-score-amendments-18-and-18a): P-S1–P-S3 missed overall; E0 static-less-than-E1 held 3/3.
2. Reproduce the FPB real-vs-G-iso excess and E1 batch-256 permutation effect from a clean source tree on Sol; the local checkout lacks the embedding cache, and the archived scorer manifest is dirty.
3. Then decide whether a Stage 2D gate test is justified. Separately, the local synthetic line can test a shift detector before adaptation and stress paired alignment with missing or incorrect pairs.

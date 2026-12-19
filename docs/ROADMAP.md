# Research roadmap

[Project home and current priorities](../README.md#what-were-pushing-on-next) · [Preregistered protocols and decision rules](../HYPOTHESES.md)

## In focus

### Stage 4a · Does depth help with distractors?

All Stage 4a development, diagnostic, and held-out jobs have completed. The diagnostic averages three development seeds and shows coherent 64-token blocks raise loss across all arms and cells. The held-out score missed P-4a1 (1/3 cells), triggering the registered decision to drop the depth-rescue direction. P-4a2 held (3/3); P-4a3 missed (0/3). The broadcast comparison does not establish equivalence. [Score, interpretation, and current Sol status](SOL_SPRINT_STATUS.md)

Stage 4-0 cleared its continuation criterion. Within-sentence nearest-neighbor affinity distinguished native tokens from distractors in all six contextual settings on development data. The top-32 gate met the clean-performance target in two settings, short of the required four. [Development result](../results/stage4_knn_dev.json)

1. Preserve the negative held-out result and close the registered depth-rescue direction; do not carry it into finance.
2. Finish the Stage 2A high-memory retries (4606343, 4606501) and read score job 4606502.
3. Apply the registered Stage 2A thresholds and controls before deciding whether Stage 2D is warranted. [Stage 4 protocol](../HYPOTHESES.md#amendment-21-2026-12-17-night-stage-4-specified-step-4-0-training-free-knn-check-fixed-before-it-is-run)

### Stage 2A · Close out text selectability

At 2026-12-19 03:50 UTC, four original tasks plus high-memory task 0 were complete, tasks 7 and 8 and high-memory task 6 were still running, and task 3 was being retried on high-memory CPU nodes. The E2/SST-2 retry uses 16 workers after 32 workers exceeded 128 GiB. Score job 4606502 waits on tasks 3, 6, 7, and 8. Check [live status](SOL_SPRINT_STATUS.md) before estimating or submitting more work.

The attention results are scored. P-S1–P-S3 await the in-progress run. Use Amendments 18 and 18a for the batch grid, ridge score direction, and LP settings. Compare real tokens against isotropic Gaussian, covariance-matched Gaussian, and permuted-label controls. The scorer provides the contrasts, which still need evaluation against the registered thresholds. Record the full score and verdicts in a results addendum. [Protocol and amendments](../HYPOTHESES.md#amendment-18-2026-12-16-stage-2a-frozen-text-embeddings-written-before-any-download-or-code) · [Selectability runner](../scripts/33_stage2a_select.py) · [Scorer](../scripts/35_score_stage2a.py)

The separate December 15 local Stage 2A protocol remains in the log. The reported six-cell study uses the December 16 protocol. [Local protocol](../HYPOTHESES.md#amendment-17-local-protocol-2026-12-15-stage-2a-frozen-embedding-tasks-selectability-test-with-permutation-null)

## Queued work

| Workstream | Entry point and dependency |
| --- | --- |
| **Stage 2D · Label-free gate** | Start with Amendments 13 and 14. Use normalized margin width and the orthogonal-to-head diagnostic. Calibrate a label-free inference gate, with a local soft-margin batch fallback when single-window feasibility is trivial. [Amendments](../HYPOTHESES.md#amendments) |
| **JEPA-SVM** | Run K-a–K-d, including the minimal-face LP and max-entropy check, then J4 and J5 on multi-sample planted data. Stage 2E depends on the unit checks and the Stage 2D gate. [JEPA-SVM design](JEPA_SVM.md) |
| **Stage 4b · Synthetic depth checks** | Preregister the parity-chain, conservation, and local-angle verification before rerunning. [Stage 4 protocol](../HYPOTHESES.md#amendment-21-2026-12-17-night-stage-4-specified-step-4-0-training-free-knn-check-fixed-before-it-is-run) |
| **Stage 3 · Classical scaling** | Q2 covers constraint generation, structure in lagged windows, margin-preserving projections, and when primal versus dual solvers are cheaper. Frozen-model scaling and distillation remain queued. Q1 and VQC are parked. [Scale design](SCALE_DESIGN.md) |
| **Independent verification** | Seek external review of the derivations and complete the remaining STOP-2 verification. [Theory notes](THEORY_NOTES.md) · [First blind audit](AUDIT_1.md) |

## Scored work

| Stage | Record |
| --- | --- |
| **1 · Synthetic training and feasibility** | G1, OVER, UNDER, and both feasibility boundaries are scored, including failed predictions. [Tables and figures](RESULTS.md) |
| **1 · Theory checks** | C1, C1b, C2, C3a, and C3b are scored. C1b refuted the proposed finite-dimension shift, and C3b exposed a gap between the convex soft-margin solution and the trained model. [Checks and limits](THEORY_NOTES.md) |
| **2A · Frozen text** | Six encoder–dataset settings scored for attention versus pooling. All four attention predictions missed. [Score](../results/score_2a_noselect.json) |
| **2B · Daily returns** | Original and fresh 2025 evaluations scored. The R2b ablation and LayerNorm reconciliation isolate the role of same-day range and volume dependence in excess feasibility. [Original study](RESULTS.md#raw-stock-returns-nothing-to-select) · [Fresh-data score](../results/score_2bc_clean.json) |
| **2C · Order books** | Short- and long-horizon evaluations scored, with an exploratory position-aware arm. A smoke run touched test days before scoring. [Protocol and disclosures](../HYPOTHESES.md#amendment-19-2026-12-16-stage-2c-limit-order-book-windows-written-before-any-feature-or-code) · [Score](../results/score_2bc_clean.json) |
| **4-0 · Distractor recognition** | Development-only check scored. P-K1 and P-K2 held. P-K3 missed. [Score](../results/stage4_knn_dev.json) |

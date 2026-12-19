# Experiment results

[Project home](../README.md) · [Roadmap](ROADMAP.md) · [Pre-registration and results log](../HYPOTHESES.md)

**Question.** Theory says one-layer softmax attention trained by gradient descent converges in direction to a max-margin token selector (the Att-SVM of Tarzanagh et al.). Does that picture describe finite training when the signal is weak, and does it help explain why attention is reported to degrade into an MLP on noisy time series?
**Result.** On a synthetic planted-token task (pre-registered, scored on held-out seeds), attention does not simply go diffuse at low signal-to-noise. In the regime with few constraints per dimension (OVER) it sparsifies on the training set at every SNR, but on a token that is not the signal: fresh-data selection is near chance up to $\rho = 1$ and does not reach 0.9 until $\rho = 4$. In the regime with many constraints per dimension (UNDER) it really does stay diffuse at low SNR, and there the Att-SVM does not exist. The feasibility boundary of the Att-SVM has a closed form at zero signal and a formula with signal, both derived here; all eight pre-registered signal cells landed within 1.2% of the prediction, including two held-out cells. On raw daily stock returns (40 large caps, 2019 to 2024), no model I tried, attention or otherwise, beats the majority-class baseline.
**Limits.** Synthetic Gaussian data for every theory claim. Under i.i.d. Gaussian tokens and a fixed query, the zero-signal boundary ($\alpha_c(T)$), the nonzero-signal CGMT boundary ($\alpha_c(\rho, T)$), the 2D norm/alignment/test-accuracy limits (`Theorem 3`, `Corollary 3.3`; the numerical check `C1` has 70 of 72 cell-metric pairs within tolerance, with two norm misses of 5% to 8%), and the soft-margin CGMT limits for all $\alpha > 0$ (`Theorem 4`, `Corollary 4.1`; the 20-seed check `C3a` matches the collapse cells and all angle and accuracy predictions, but the norm prediction misses by 10% to 17% in 3 of 9 cells at one Monte Carlo seed and not at another) have proofs in [docs/THEORY_NOTES.md](THEORY_NOTES.md) (Sections 1–4 and 7–10; internally checked, none externally refereed). Literature comparisons are in [docs/PRIOR_ART.md](PRIOR_ART.md). Several pre-registered training predictions failed (below), and two pre-registered checks went against me: the proposed `-2/d` finite-$d$ shift (`C1b`) was not found, so the small bias in the phase-diagram results is unexplained, and the soft-margin QP (`C3b`) collapses to zero below $\rho = 4$ on the `UNDER` setting while the trained softmax model does not, so Theorem 4 does not describe training there. `C2` passed (the local Att-SVM exists in 20/20 runs at every $\rho$ tried and the trained direction matches it, cosine 0.99), but the planted token is selected in only 3% to 55% of runs. The real-data Stage 2B study is raw daily returns only, with survivorship bias (the excess feasibility needs the same-day link between extreme returns and range/volume, not heavy tails alone, per `R2b` and an exploratory reconciliation script; per-token LayerNorm removes it; one 2019 to 2024 window); Stage 2B v2, frozen text embeddings (2A) and order-book data (2C) have been run; see the section after the Stage 2B table. Stage 2A selectability is now scored: P-S1, P-S2 and P-S3 all missed their aggregate thresholds; the E0 static-control comparison held in all three datasets. The archived score used 100 batches per condition and has a dirty-source manifest; see the Stage 2A score below and RESULTS 10 in the preregistration log. A blind audit by a fresh agent (code, raw results and pre-registration only) found no test-data leakage and reproduced 23 of 25 headline numbers; the two mismatches were errors in my write-up, now corrected in an errata entry ([docs/AUDIT_1.md](AUDIT_1.md)). It also found weaknesses I have not fixed: several raw inputs were produced on dirty trees, the T4 pass is an interpolation artefact, and the Stage 2B arm comparison is not clean (the fixed-head attention arm has no intercept).

Every number below is a row of [CLAIMS.csv](../CLAIMS.csv), checked against result files with manifests (git SHA, host, seeds) by `scripts/verify_claims.py`.

![selection and sparsity against SNR](../charts/selection_vs_snr.png)

![feasibility boundary](../charts/phase_boundary.png)

## The setup

- **Model.** $f(X) = v^\top X^\top \mathrm{softmax}(X W z)$ with fixed head $v$ and fixed query $z$, logistic loss, full-batch gradient descent from $W = 0$. With a fixed query only $p = W z$ matters (checked by a Lemma-1 test), so the model is a softmax over $x_t^\top p$.
- **Att-SVM.** The minimum-norm $p$ such that the chosen token beats every other token by margin 1. It exists only if those $n(T-1)$ constraints are jointly satisfiable, which is a geometric condition on the data.
- **Planted data.** $n$ sequences of $T$ Gaussian tokens in $\mathbb{R}^d$. One token per sequence carries the label and a key signal of strength $\rho$ (signal over noise). The Bayes accuracy ceiling is $\Phi(\rho)$.
- **Two regimes, scored once on held-out seeds and configs.** OVER-test ($n=48,\ T=24,\ d=96$): the Att-SVM is feasible once $\rho$ is large enough. UNDER-test ($n=512,\ T=32,\ d=8$): far more margin constraints than dimensions.

## Results

Median over 20 held-out seeds, 99.17% bootstrap CIs (Bonferroni over the pre-registered family).

**OVER-test, step size 2.0, 1e6 steps.**

| $\rho$ | fresh-data selection (1e5 steps) | planted Att-SVM feasible (of 20) |
|---|---|---|
| 0.25 | 0.043 [0.038, 0.047] | 0 |
| 1 | 0.052 [0.044, 0.066] | 1 |
| 2 | 0.217 [0.200, 0.236] | 20 |
| 4 | 0.9015 [0.890, 0.919] | 20 |
| 8 | 1.00 | |

Chance is $1/T$. Test accuracy is 0.52 at $\rho$ 1 and 0.96 at $\rho$ 4. At $\rho$ 0.25 the training mass on the top token is 1.00 after 1e6 steps, yet fresh-data selection is 0.043: the model concentrates on a token that does not generalise. The score-argmax Att-SVM is feasible in 0 of 20 seeds at $\rho$ 0.25 and in 20 of 20 at $\rho$ 4.

**UNDER-test, step size 8.0, 1e6 steps.**

| $\rho$ | train mass on top token | planted Att-SVM feasible (of 20) |
|---|---|---|
| 0.1 | 0.283 [0.220, 0.373] | |
| 1 | 0.365 [0.347, 0.422] | |
| 2 | 0.751 [0.685, 0.782] | |
| 4 | 0.983 [0.975, 0.996] | 0 |
| 8 | 1.00 | 20 |

At $\rho$ 1 fresh-data selection is 0.155 and at $\rho$ 4 it is 0.954, and test accuracy at $\rho$ 0.1 is 0.506, so low-SNR attention here stays diffuse and useless. At $\rho$ 4 the model selects well although no separating Att-SVM exists: soft selection works without a margin solution. The feasibility threshold is bracketed in (4, 8], with an interpolated value of 5.66 (prediction 6.2; the grid is too coarse for a tighter statement).

A step-size check at 2.0 on the same seeds reproduced the low and mid-$\rho$ medians, so the diffuse behaviour is not an artefact of the large step.

## Scorecard against the pre-registered predictions

[HYPOTHESES.md](../HYPOTHESES.md) was committed before any scored run; amendments are dated and misses are recorded.

| Test | Outcome |
|---|---|
| G1 (reproduce the separable regime) | Pass. Median cosine to the planted-target Att-SVM is 0.982 and to the score-argmax Att-SVM is 0.845 (both far from converged), selection fraction 1.00. |
| T1 (train sparsity at low SNR) | The "attention goes diffuse at low SNR" rival is rejected in OVER; the "sparsify at any SNR" rival holds. |
| T2 (fresh-data selection rises with $\rho$) | **Fail, near miss.** The lower CI bound at $\rho$ 4 is 0.8895, below the pre-registered 0.9. |
| T3 (alignment at low SNR) | **Not testable**: the Att-SVM it needs does not exist at $\rho$ 0.25. |
| T4 (feasibility threshold) | Pass, resolution-limited (see above). |
| T5 (sparsity below and above the threshold) | **Fail, near miss** at $\rho$ 2, where train mass is 0.751 with upper CI 0.782, above the pre-registered 0.7. |
| T6 (sparsification gets slower at low SNR) | **Fail overall.** Spearman is -0.741 in OVER and -0.894 in UNDER; the pre-registered bar is -0.8 in both. |

## A feasibility boundary in closed form

With zero signal, a random token configuration is feasible exactly when $n/d$ is below $\alpha_c(T) = 1 / \delta$, where $\delta$ is the statistical dimension of the cone of score vectors in which the planted token is the maximum. This comes from the approximate kinematic formula for random subspaces and cones; it gives Cover's value of 2 at $T = 2$. I derived it after looking at small-dimension pilot scans, with no fitted parameter, then tested it on fresh seeds at $d = 400$ (100 repetitions per point) and $d = 800$ (30 repetitions, wider intervals). Empirical 50% crossings against the prediction:

| $T$ | predicted $\alpha_c$ | measured, $d = 400$ | measured, $d = 800$ |
|---|---|---|---|
| 2 | 2.000 | 1.990 [1.976, 2.009] | 1.988 [1.956, 2.016] |
| 4 | 0.924 | 0.921 [0.916, 0.928] | 0.918 [0.912, 0.926] |
| 6 | 0.679 | 0.682 [0.675, 0.688] | |
| 8 | 0.570 | 0.566 [0.558, 0.574] | 0.566 [0.558, 0.574] |
| 12 | 0.458 | 0.459 [0.455, 0.463] | |
| 16 | 0.399 | 0.397 [0.394, 0.400] | 0.398 [0.391, 0.404] |

All pre-registered checks pass (the known-answer check at $T = 2$, monotonic decrease in $T$, and agreement within 4%). $T = 6$ and 12 were held out from the pilot scans. See [docs/THEORY_NOTES.md](THEORY_NOTES.md) for the Farkas-polarity strict-feasibility formulation and the star-cone isotonic scaling $\delta(C_T^\circ) = 2\ln T - 3\ln(2\ln T) + O(1)$, showing why capacity shrinks logarithmically rather than linearly in $T$. I do not claim the zero-signal formula is new.

## With signal: the same boundary, shifted

With a planted key signal $\rho$ the zero-signal argument breaks, because the signal shifts the planted token in one coordinate. I derived a formula by Gordon-style comparison (CGMT): $\alpha_c(\rho, T) = 1 / \min_{\tau \ge 0} \mathbb{E}\lVert \Pi_{C^\circ}(g - B_\tau)\rVert^2$, where $B_\tau$ is the signal shift (`Theorem 2`, 2D norm/margin/alignment/test-accuracy `Theorem 3` & `Corollary 3.3`, and convex soft-margin `Theorem 4` & `Corollary 4.1` for all $\alpha > 0$ in [docs/THEORY_NOTES.md](THEORY_NOTES.md) and `AMENDMENT 13`–`14`; note `Theorem 4` covers the convex soft-margin QP, not directly non-convex softmax ERM). I checked the boundary formula on development seeds at $d = 100$ first, wrote the predictions and the 5% tolerance into [HYPOTHESES.md](../HYPOTHESES.md) (AMENDMENT 11), then scored it once at $d = 400$ with 60 repetitions per grid point, including two cells the formula was never tuned on.

| $T$ | $\rho$ | predicted | measured | 98.3% CI | error |
|---|---|---|---|---|---|
| 4 | 0.5 | 0.9873 | 0.9784 | [0.9708, 0.9873] | -0.9% |
| 4 | 1 | 1.2095 | 1.2030 | [1.1914, 1.2164] | -0.5% |
| 4 | 2 | 2.704 | 2.6716 | [2.6263, 2.722] | -1.2% |
| 6 | 1.5 (held out) | 1.1727 | 1.1662 | [1.1578, 1.1993] | -0.6% |
| 8 | 0.5 | 0.6012 | 0.5957 | [0.5876, 0.6039] | -0.9% |
| 8 | 1 | 0.7152 | 0.7111 | [0.6975, 0.7329] | -0.6% |
| 8 | 2 | 1.4625 | 1.4534 | [1.4406, 1.4747] | -0.6% |
| 12 | 1 (held out) | 0.5622 | 0.5674 | [0.5493, 0.5754] | +0.9% |

All eight are within the pre-registered 5% (F3a pass), and the threshold rises with $\rho$ in the two $T$ values that have three cells (F3b pass). Seven of eight measured values are below the prediction (mean error about -0.5%), which is consistent with, but does not confirm, a finite-$d$ effective noise dimension shift of $(d - 2)/d - 1 = -0.50\%$ (the errors are also about 2.4 standard errors from zero; check `C1b` in [HYPOTHESES.md](../HYPOTHESES.md) is the real test). It is one dimension, Gaussian tokens and a fixed query, so it says nothing about correlated tokens or other $d$.

## Raw stock returns: nothing to select

Stage 2B asks the same question on real data with no theory assumptions: next-day direction from the last 20 days of daily open, high, low, close and volume (five features per day), 20 development tickers for tuning and 20 disjoint test tickers scored once on 2019 to 2024 (30,099 test samples, no refit). Five arms with equal tuning: two attention models (theory form and learned head), mean-pooled logistic regression, flattened logistic regression and an MLP.

| Arm | Test accuracy | minus majority | 99% month-block CI of the difference |
|---|---|---|---|
| majority class (up-days) | 0.5271 | | |
| A1 attention, theory form | 0.5167 | -0.0105 | [-0.0214, 0.0006] |
| A2 attention, learned head | 0.5256 | -0.0016 | [-0.0084, 0.0050] |
| B1 mean-pool logistic | 0.5236 | -0.0036 | [-0.0105, 0.0032] |
| B2 flattened logistic | 0.5198 | -0.0074 | [-0.0200, 0.0056] |
| B3 MLP | 0.5079 | -0.0192 | [-0.0403, 0.0018] |

![Stage 2B](../charts/stage2b.png)

No arm beats the majority baseline and every interval includes zero. Attention is not better than the simpler models (A1 is 0.7 points below the best of them). The theory form of attention stays diffuse on this data (median top-token attention mass 0.145 against 0.111 for a permuted-label control). A separate check, whether an Att-SVM exists for small batches of real return windows, found real windows more selectable than Gaussian noise (up to 0.092 above it, within the 0.10 tolerance I set; `+0.097` at $n_b = 4$ in `R2b`), and identical with the labels shuffled; subsequent ablations (`R2b`, `stage2b_reconcile.json`) show the excess comes from same-day $|r_t| \leftrightarrow (\text{range}, \text{volume})$ copula dependence (eliminated by per-token LayerNorm), not from heavy-tailed marginals or any return signal. Survivorship bias applies: the tickers are current large caps, so returns are biased upward. This is not a trading result.

## Fresh returns, text and order books: attention is not the bottleneck, and not the fix

**Stage 2B v2** (fresh 2025 data on 40 held-out tickers, fixed in `AMENDMENT 15` and `17`). No arm beats the constant forecast. Attention arms A1 and A1b are significantly worse (log loss above the constant by +0.0028 and +0.0027, month-block 99.17% intervals above 0); A2, B1, B2 and B3 are not distinguishable from it. Four of five predictions held (V1, V3, V4, V5); V2 missed (an intercept on A1 changed log loss by only 9.5e-5, below the 5e-4 I required). The positive control that plants an edge in the highest-range day was detected by all six arms, so the null is not an artefact of the arms being unable to see content.

**Stage 2C** (Nasdaq ITCH order-book windows, 32 snapshots of 20 features, `AMENDMENT 19`). Short-horizon signal is real: the best arm improves on the constant by 0.0436 log loss at h = 16. At h = 8192, the best arm is worse than the constant by 0.0050, so the long-horizon result is not a residual gain. Plain attention puts 0.12 of its weight on the last 4 snapshots at both horizons, which is mean pooling; it cannot single out the last snapshot because its tokens are exchangeable. P-C3 (attention drifts to mean pooling as horizon grows) therefore missed, for an architectural reason, not an SNR reason. An exploratory variant with a position input (A2P) moves from 0.89 of its weight on the last 4 snapshots at h = 16 to 0.12 at h = 8192; I have not tested why. Test days were touched once in a 300-window smoke run (`AMENDMENT 19b`).

**Stage 2A** (frozen MiniLM and FinBERT token states on SST-2, Financial PhraseBank and Twitter financial news, 6 cells, `AMENDMENT 18`). All four pre-registered predictions missed. With clean labels and no distractors, attention beats mean pooling in all 6 cells but significantly in only 3 (log-loss gap +0.063, +0.067 and +0.045). Adding 64 distractor tokens reversed that: attention is significantly worse than mean pooling in 3 cells (gap -0.072, -0.049 and -0.034), the opposite of the direction I predicted. Why is untested, and I do not claim it supports or refutes "low SNR explains degeneration".

The separate training-free selectability score also missed all three aggregate predictions. At the G-iso transition batch, real-minus-G-iso feasibility was 0.05, 0.48 and 0.05 for E1 (SST-2, FPB, TFN), and 0.02, 0.55 and 0.02 for E2. Thus the registered 0.10 advantage appeared only in FPB. Covariance matching removed at least 70% of the excess only for E2/SST-2. Permuted labels changed E1 feasibility by 0.28–0.75 at batch size 256, while E2 stayed within the 0.05 bound at all primary sizes. The static E0 control was less selectable than E1 in all three datasets. Each condition used 100 batches with zero LP errors. Re-scoring all nine archived shards reproduced the archived metrics exactly, validating score aggregation but not independently repeating the LP solves. The scorer manifest is marked dirty, and the local checkout has no embedding cache or raw Stage 2A inputs; a fresh, focused validation is still needed before a mechanistic claim. [Cell-level table and verdicts](../HYPOTHESES.md#results-10-2026-12-19-stage-2a-selectability-score-amendments-18-and-18a) · [Archived score](../random%20stuff/sol-sprint/sol-4586196/runs/score-select.json)

![Feasibility across batch sizes for real tokens and controls, with the registered transition batch and exploratory FinBERT size marked.](../charts/stage2a-selectability.png)

![Attention versus mean pooling on clean text and text with 64 distractors, with 99% intervals across all six settings.](../charts/text_dilution.png)

## Stage 4-0 · Recognizing distractors from context

With 64 distractors per sentence, within-sentence nearest-neighbor affinity gave mean AUCs of 0.849–0.966 for contextualized tokens and 0.502–0.541 for static embeddings. P-K1 and P-K2 held. Keeping the 32 highest-affinity tokens improved development log loss under dilution in all six settings, but recovered to within 0.02 of clean mean pooling in only two, so P-K3 missed. Native tokens share a sentence and distractors come from separate sentences, which contributes to the geometric separation. All measurements here are on development data. [Recorded analysis](../HYPOTHESES.md#results-8-2026-12-17-stage-4-0-training-free-knn-native-versus-foreign-check-amendment-21-dev-split-only) · [Saved scores](../results/stage4_knn_dev.json)

## Stage 4a · Coherent-block diagnostic and held-out test

The development diagnostic averaged three trained seeds per cell. A coherent 64-token foreign block raised log loss for all four arms in all three designated settings. SA2 and broadcast often incurred larger increases than M2, and SA2's final-pooling-only mask did not remove the full penalty. This is descriptive mechanism evidence, not the held-out decision. [Diagnostic values](../random%20stuff/sol-sprint/readout/stage4a-diagnostic-score.json)

The once-only held-out score used 10 refit seeds per arm and cell. Positive comparator-minus-SA2 gaps favor SA2; intervals are 99% sentence-bootstrap intervals.

| Encoder and dataset | Distractors | M1 − SA2 | M2 − SA2 | Broadcast − SA2 |
| --- | ---: | ---: | ---: | ---: |
| MiniLM · SST-2 | 0 | -0.023 [-0.052, +0.005] | -0.043 [-0.066, -0.020] | -0.021 [-0.039, -0.005] |
| FinBERT · SST-2 | 0 | +0.021 [-0.007, +0.047] | -0.024 [-0.044, -0.005] | +0.002 [-0.010, +0.013] |
| FinBERT · Twitter Finance | 0 | +0.036 [+0.008, +0.064] | -0.031 [-0.053, -0.008] | +0.029 [+0.003, +0.055] |
| MiniLM · SST-2 | 64 | +0.010 [+0.001, +0.019] | +0.012 [-0.001, +0.024] | -0.011 [-0.025, +0.005] |
| FinBERT · SST-2 | 64 | +0.018 [-0.010, +0.045] | +0.012 [-0.016, +0.038] | +0.002 [-0.027, +0.031] |
| FinBERT · Twitter Finance | 64 | -0.001 [-0.012, +0.009] | +0.033 [+0.011, +0.054] | -0.007 [-0.029, +0.016] |

![Held-out paired loss differences with registered 99% intervals.](../charts/stage4a-test.png)

- **P-4a1 missed (1/3; 2 required):** SA2 beat M2 with a positive interval only for FinBERT/Twitter Finance at k=64. The registered kill rule fires; the depth-rescue claim is closed and not carried into Stage 2B/C.
- **P-4a2 held (3/3):** at k=64, SA2's mean loss was within 0.02 of M1 or better in each confirmatory cell.
- **P-4a3 missed (0/3; 2 required):** at k=0, M2's mean loss was more than 0.02 below SA2 in every cell; all three intervals were below zero.
- At k=64, broadcast-minus-SA2 means were within ±0.02 and all intervals crossed zero. The wide intervals do not establish equivalence or a pairwise-context benefit.

Full numeric results and the development-seed correction are in the [Sol status page](SOL_SPRINT_STATUS.md) and [held-out scorecard](../random%20stuff/sol-sprint/readout/stage4a-test-score.json).

## Exploratory synthetic covariance adaptation

Six small Gaussian experiments suggest that identity initialization and unlabeled whitening can help when train and test share a distortion; a mismatched covariance can harm, and target whitening alone does not fix a new rotation. A small matched target sample helped in the tested setup, while frozen-model alignment under rotation required paired examples. Cue and partner-key interventions returned performance near chance. These experiments are exploratory and say nothing about performance on real embeddings. [Rounds and caveats](../random%20stuff/sol-sprint/readout/adaptive-initialization.md) · [Covariance mismatch, calibration, and online adaptation](../random%20stuff/sol-sprint/readout/covariance-mismatch.md)

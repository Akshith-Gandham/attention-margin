**[Theory Notes →](https://github.com/Akshith-Gandham/attention-margin/wiki/Theory-Notes)** full derivations, proofs, Stage 2B mechanism reconciliation, and check audits (Sections 1–10; theorems labelled **Proved (paper-level)**, not yet externally audited). Source: [docs/THEORY_NOTES.md](docs/THEORY_NOTES.md).

# attention-margin

![python](https://img.shields.io/badge/python-3.12%2B-blue) ![mypy](https://img.shields.io/badge/mypy-strict-blue) ![ruff](https://img.shields.io/badge/lint-ruff-informational) ![license](https://img.shields.io/badge/license-MIT-green)

---

**Question.** Theory says one-layer softmax attention trained by gradient descent converges in direction to a max-margin token selector (the Att-SVM of Tarzanagh et al.). Does that picture describe finite training when the signal is weak, and does it help explain why attention is reported to degrade into an MLP on noisy time series?
**Result.** On a synthetic planted-token task (pre-registered, scored on held-out seeds), attention does not simply go diffuse at low signal-to-noise. In the regime with few constraints per dimension (OVER) it sparsifies on the training set at every SNR, but on a token that is not the signal: fresh-data selection is near chance up to $\rho = 1$ and does not reach 0.9 until $\rho = 4$. In the regime with many constraints per dimension (UNDER) it really does stay diffuse at low SNR, and there the Att-SVM does not exist. The feasibility boundary of the Att-SVM has a closed form at zero signal and a formula with signal, both derived here; all eight pre-registered signal cells landed within 1.2% of the prediction, including two held-out cells. On raw daily stock returns (40 large caps, 2019 to 2024), no model I tried, attention or otherwise, beats the majority-class baseline.
**Limits.** Synthetic Gaussian data for every theory claim. Under i.i.d. Gaussian tokens and a fixed query, the zero-signal boundary ($\alpha_c(T)$), the nonzero-signal CGMT boundary ($\alpha_c(\rho, T)$), the 2D norm/alignment/test-accuracy limits (`Theorem 3`, `Corollary 3.3`; the numerical check `C1` has 70 of 72 cell-metric pairs within tolerance, with two norm misses of 5% to 8%), and the soft-margin CGMT limits for all $\alpha > 0$ (`Theorem 4`, `Corollary 4.1`; the 20-seed check `C3a` matches the collapse cells and all angle and accuracy predictions, but the norm prediction misses by 10% to 17% in 3 of 9 cells at one Monte Carlo seed and not at another) have proofs in [docs/THEORY_NOTES.md](docs/THEORY_NOTES.md) (Sections 1–4 and 7–10; internally checked, none externally refereed). Literature comparisons are in [docs/PRIOR_ART.md](docs/PRIOR_ART.md). Several pre-registered training predictions failed (below), and two pre-registered checks went against me: the proposed `-2/d` finite-$d$ shift (`C1b`) was not found, so the small bias in the phase-diagram results is unexplained, and the soft-margin QP (`C3b`) collapses to zero below $\rho = 4$ on the `UNDER` setting while the trained softmax model does not, so Theorem 4 does not describe training there. `C2` passed (the local Att-SVM exists in 20/20 runs at every $\rho$ tried and the trained direction matches it, cosine 0.99), but the planted token is selected in only 3% to 55% of runs. The real-data Stage 2B study is raw daily returns only, with survivorship bias (the excess feasibility needs the same-day link between extreme returns and range/volume, not heavy tails alone, per `R2b` and an exploratory reconciliation script; per-token LayerNorm removes it; one 2019 to 2024 window); Stage 2B v2, frozen text embeddings (2A) and order-book data (2C) have been run; see the two sections after the Stage 2B table. Their selectability checks for 2A (P-S1..S3) are still running. A blind audit by a fresh agent (code, raw results and pre-registration only) found no test-data leakage and reproduced 23 of 25 headline numbers; the two mismatches were errors in my write-up, now corrected in an errata entry ([docs/AUDIT_1.md](docs/AUDIT_1.md)). It also found weaknesses I have not fixed: several raw inputs were produced on dirty trees, the T4 pass is an interpolation artefact, and the Stage 2B arm comparison is not clean (the fixed-head attention arm has no intercept).

Every number below is a row of [CLAIMS.csv](CLAIMS.csv), checked against result files with manifests (git SHA, host, seeds) by `scripts/verify_claims.py`.

![selection and sparsity against SNR](charts/selection_vs_snr.png)

![feasibility boundary](charts/phase_boundary.png)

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

[HYPOTHESES.md](HYPOTHESES.md) was committed before any scored run; amendments are dated and misses are recorded.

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

All pre-registered checks pass (the known-answer check at $T = 2$, monotonic decrease in $T$, and agreement within 4%). $T = 6$ and 12 were held out from the pilot scans. See [docs/THEORY_NOTES.md](docs/THEORY_NOTES.md) for the Farkas-polarity strict-feasibility formulation and the star-cone isotonic scaling $\delta(C_T^\circ) = 2\ln T - 3\ln(2\ln T) + O(1)$, showing why capacity shrinks logarithmically rather than linearly in $T$. I do not claim the zero-signal formula is new.

## With signal: the same boundary, shifted

With a planted key signal $\rho$ the zero-signal argument breaks, because the signal shifts the planted token in one coordinate. I derived a formula by Gordon-style comparison (CGMT): $\alpha_c(\rho, T) = 1 / \min_{\tau \ge 0} \mathbb{E}\lVert \Pi_{C^\circ}(g - B_\tau)\rVert^2$, where $B_\tau$ is the signal shift (`Theorem 2`, 2D norm/margin/alignment/test-accuracy `Theorem 3` & `Corollary 3.3`, and convex soft-margin `Theorem 4` & `Corollary 4.1` for all $\alpha > 0$ in [docs/THEORY_NOTES.md](docs/THEORY_NOTES.md) and `AMENDMENT 13`–`14`; note `Theorem 4` covers the convex soft-margin QP, not directly non-convex softmax ERM). I checked the boundary formula on development seeds at $d = 100$ first, wrote the predictions and the 5% tolerance into [HYPOTHESES.md](HYPOTHESES.md) (AMENDMENT 11), then scored it once at $d = 400$ with 60 repetitions per grid point, including two cells the formula was never tuned on.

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

All eight are within the pre-registered 5% (F3a pass), and the threshold rises with $\rho$ in the two $T$ values that have three cells (F3b pass). Seven of eight measured values are below the prediction (mean error about -0.5%), which is consistent with, but does not confirm, a finite-$d$ effective noise dimension shift of $(d - 2)/d - 1 = -0.50\%$ (the errors are also about 2.4 standard errors from zero; check `C1b` in [HYPOTHESES.md](HYPOTHESES.md) is the real test). It is one dimension, Gaussian tokens and a fixed query, so it says nothing about correlated tokens or other $d$.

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

![Stage 2B](charts/stage2b.png)

No arm beats the majority baseline and every interval includes zero. Attention is not better than the simpler models (A1 is 0.7 points below the best of them). The theory form of attention stays diffuse on this data (median top-token attention mass 0.145 against 0.111 for a permuted-label control). A separate check, whether an Att-SVM exists for small batches of real return windows, found real windows more selectable than Gaussian noise (up to 0.092 above it, within the 0.10 tolerance I set; `+0.097` at $n_b = 4$ in `R2b`), and identical with the labels shuffled; subsequent ablations (`R2b`, `stage2b_reconcile.json`) show the excess comes from same-day $|r_t| \leftrightarrow (\text{range}, \text{volume})$ copula dependence (eliminated by per-token LayerNorm), not from heavy-tailed marginals or any return signal. Survivorship bias applies: the tickers are current large caps, so returns are biased upward. This is not a trading result.

## Fresh returns, text and order books: attention is not the bottleneck, and not the fix

**Stage 2B v2** (fresh 2025 data on 40 held-out tickers, fixed in `AMENDMENT 15` and `17`). No arm beats the constant forecast. Attention arms A1 and A1b are significantly worse (log loss above the constant by +0.0028 and +0.0027, month-block 99.17% intervals above 0); A2, B1, B2 and B3 are not distinguishable from it. Four of five predictions held (V1, V3, V4, V5); V2 missed (an intercept on A1 changed log loss by only 9.5e-5, below the 5e-4 I required). The positive control that plants an edge in the highest-range day was detected by all six arms, so the null is not an artefact of the arms being unable to see content.

**Stage 2C** (Nasdaq ITCH order-book windows, 32 snapshots of 20 features, `AMENDMENT 19`). Short-horizon signal is real: the best arm beats the constant by 0.0436 log loss at h = 16 and by 0.0050 at h = 8192, a ratio of -0.115 between long and short horizon. Plain attention puts 0.12 of its weight on the last 4 snapshots at both horizons, which is mean pooling; it cannot single out the last snapshot because its tokens are exchangeable. P-C3 (attention drifts to mean pooling as horizon grows) therefore missed, for an architectural reason, not an SNR reason. An exploratory variant with a position input (A2P) moves from 0.89 of its weight on the last 4 snapshots at h = 16 to 0.12 at h = 8192; I have not tested why. Test days were touched once in a 300-window smoke run (`AMENDMENT 19b`).

**Stage 2A** (frozen MiniLM and FinBERT token states on SST-2, Financial PhraseBank and Twitter financial news, 6 cells, `AMENDMENT 18`). All four pre-registered predictions missed. With clean labels and no distractors, attention beats mean pooling in all 6 cells but significantly in only 3 (log-loss gap +0.063, +0.067 and +0.045). Adding 64 distractor tokens reversed that: attention is significantly worse than mean pooling in 3 cells (gap -0.072, -0.049 and -0.034), the opposite of the direction I predicted. Why is untested, and I do not claim it supports or refutes "low SNR explains degeneration".

## Not done yet

- Stage 2A selectability (P-S1..S3) is running; the Stage 2D gate and the exploratory Stage 4 (`AMENDMENT 20`, no predictions yet) are not built.
- The selectability gate (upgraded in `AMENDMENT 13` and `14`: oracle normalized single-window margin width $(\|p_{\mathrm{mm}}^{(i)}\|_2 \overline{\|x_i\|_2})^{-1}$, mandatory orthogonal-to-head $p \perp v$ Att-SVM diagnostic, label-free test-time gate, and local-neighborhood soft-margin batch fallback for $d \ge T-1$) is specified but not calibrated or built.
- Independent external review of the proofs in [docs/THEORY_NOTES.md](docs/THEORY_NOTES.md) (all Sections 1–10), with the numerical checks `C1`, `C1b`, `C2`, `C3a`, `C3b` and `R2b` all scored in `RESULTS 6`.
- Exploratory plans, no results yet: `JEPA_SVM` unit checks `K-a..K-d` (`K-d` minimal-face LP/max-entropy operationalized) and multi-sample planted checks `J4`/`J5` ([docs/JEPA_SVM.md](docs/JEPA_SVM.md)), structured fast solvers (`Q2` in `AMENDMENT 10`), and synced Stage 3 priorities in [docs/ROADMAP.md](docs/ROADMAP.md) (`Q1`/VQC quantum side studies parked). See `docs/` and `HYPOTHESES.md` `AMENDMENT 13`–`16a`.

## Reproduce

    pip install -e ".[dev]"
    make reproduce

`make reproduce` ran in 965 s (16 min) on the main machine (Windows 11, 20 CPU cores, no GPU, float64 CPU) with every step passing. It runs lint, `mypy --strict` and the full test suite, then rescores every stored raw result (G1, OVER, UNDER, phase diagram at $d = 400$, F3) and checks each against the stored scored file (identical), regenerates from scratch the G1 test cell (20 seeds, $10^5$ steps), the first 20 repetitions of one zero-signal phase cell ($T = 2$) and one signal cell ($T = 4$, $\rho = 0.5$), and the whole Stage 2B test (needs `data/`, fetched by `scripts/13_fetch_data.py`) and checks each against the stored raw data, then verifies all 65 claims in `CLAIMS.csv` with `--strict` and rebuilds the charts. Not covered: the multi-hour sweeps themselves (OVER and UNDER at $10^6$ steps, the full phase grids), which together took about 19 hours of single-machine time and are not rerun here; their stored raw outputs are what the rescoring step reads. Individual targets: `make test`, `make test-slow`, `make verify`, `make charts`, `make rescore`, `make regen`.

Scored sweeps run on the main machine in float64. A float32 CPU and GPU parity check on a sample cell agreed with the float64 reference within the tolerances fixed in `docs/K3_PARITY.md`. Some phase-diagram shards (all $d = 800$ cells for $T = 8, 16$, and three of the eight signal cells) ran on a second machine after an exact-agreement check on a cell computed on both (90 of 90 feasibility flags identical). Stage 2B data comes from Yahoo through `yfinance` (not redistributed; checksums in the manifests).

## Layout

- `src/attnmargin/`: data model, Att-SVM solver (QP and feasibility LP), trainer, metrics, manifests.
- `scripts/`: sweeps, scoring, verification, phase-diagram runs, Stage 2B runner, charts.
- `charts/`: figures built from the result files.
- `results/`: result JSONs with manifests, tuning and rerun logs.
- `docs/`: prior art (`PRIOR_ART.md`), formal setup, full CGMT/conic derivations (`THEORY_NOTES.md`), blind audit (`AUDIT_1.md`), synced roadmap (`ROADMAP.md`), and notes on scale, kernel and JEPA ideas (`JEPA_SVM.md`).
- `HYPOTHESES.md`: pre-registered hypotheses, kill criteria, dated amendments.

MIT licence.

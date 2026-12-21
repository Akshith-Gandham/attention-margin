# Pre-registered hypotheses

Written 2026-12-14, before any code or experiment exists. Later changes are marked AMENDMENT with date and reason. Model, data and metric definitions are in `docs/`FORMAL_SETUP`.md` and frozen with this file. Prior art in `docs/PRIOR_ART.md`: SNR dependence of token selection is not new (Sakamoto and Sato); this is a measurement study.

## Question

Does a one-layer softmax attention model trained by gradient descent select a single token and align with the Att-SVM direction when the signal is strong, and how does that change as SNR falls? Is the failure, if any, a margin/feasibility failure, a slow-training failure, or no failure at all?

## Regimes and splits

Two regimes, because Att-SVM feasibility is a dimension condition ($d \ge \max(T-1, n)$ is feasible for generic data):

| Name | $n$ | $T$ | $d$ | Role |
|---|---|---|---|---|
| OVER-dev | 32 | 16 | 64 | dev |
| UNDER-dev | 256 | 16 | 8 | dev |
| OVER-test | 48 | 24 | 96 | held-out config |
| UNDER-test | 512 | 32 | 8 | held-out config |

- $\rho$ grid: {0.1, 0.25, 0.5, 1, 2, 4, 8}. Other settings fixed: $\sigma = 1$, $v = e_1$, $z = e_2$, logistic loss, full-batch GD, $W(0) = 0$, no ridge, float64 CPU for scored runs.
- Dev seeds 0..9 on dev configs: used to choose the step size $\eta$ (from a grid of 4 values, rule: the largest $\eta$ with monotone training loss), the step budgets, solver tolerance and the convergence diagnostics. At most 3 tuning rounds, logged in `results/TUNING_LOG.md`.
- Test seeds 1000..1019 (20 seeds) on test configs: scored once per hypothesis. Reruns after code changes go in `results/RERUN_LOG.md` and first-run numbers stay reported.
- Step budgets: B1 = 1e3, B2 = 1e4, B3 = 1e5, B4 = 1e6 (B4 only if cost allows; otherwise stated). Primary budget is B3, extended budget B4.
- Intervals: percentile bootstrap over seeds (10,000 resamples), at 99.17% (Bonferroni over the 6 confirmatory tests, family $\alpha$ 0.05). Exploratory results get 95% intervals and are labelled exploratory.
- Seeds are independent datasets and initialisations ($W(0) = 0$ so init is fixed): variation is over data draws.

## Gate G1 (reproduction of the separable regime)

OVER-test (and OVER-dev for tuning), $\rho = 4$, budget B3: median over seeds of $F$ (train) $\ge$ 0.95 and median $\cos_{\text{score}} \ge 0.8$, with the lower bootstrap bound of the median $\cos_{\text{score}} \ge 0.7$.

- Fail after 3 dev tuning rounds: stop, report why (initialisation, step size, solver, theory assumptions), do not proceed to Stage 2. Kill K1.
- Note: GD converges to Att-SVM only at $O(1/\log t)$ (Vasudeva et al.). I expect cos well below 0.99 at B3 and say so; 0.8 is my dev-informed floor, not a theory number. It is fixed before any scored run.

## Hypotheses

Notation: $M$ = top-token mass, $F$ = selection fraction on fresh test data (chance $1/T$), $F_{\text{score}}$ = selection of the score-argmax token, $H$ = normalised entropy. All at budget B3 unless said otherwise.

**$H_A$ (the stated hypothesis, "SNR fragility").** As SNR falls, attention stays diffuse or unstable on the training set, learned direction stops matching Att-SVM, and this occurs at an SNR threshold.

**$H_{R1}$ (rival 1, "sparsify regardless").** Attention reaches high top-token mass on the training set at every SNR given enough steps, by selecting the training score-argmax token (noise tokens included). The learned direction aligns with $\mathrm{SVM}_{\text{score}}$ at every SNR. Only generalisation (selection of the planted token on fresh data) falls with SNR.

**$H_{R2}$ (rival 2, "asymptotics do not describe finite training").** At the budgets used, cos to either SVM stays below 0.5 even at high SNR and increases only like 1/log $t$, so alignment cannot be used to distinguish SNR regimes at feasible budgets.

### Confirmatory tests (Bonferroni family of 6)

**T1 (OVER-test, train sparsity vs SNR; discriminates $H_A$ and $H_{R1}$).**
- $H_{R1}$ predicts: $M(\rho = 0.25) \ge 0.9$ at budget B4 (fall back to B3 if B4 is not run, stated).
- $H_A$ predicts: $M(\rho = 0.25) \le 0.5$ at B4 and $M(\rho = 4) \ge 0.9$ at B3.
- My probability: $H_{R1}$ 55%, $H_A$ 25%, neither 20%. In OVER with $n = 32$ and $d = 64$ the score-argmax SVM is feasible, so GD can drive training loss to zero without the planted token.
- Scoring: reject $H_A$ if the lower bound of $M(0.25)$ at B4 > 0.5. Reject $H_{R1}$ if the upper bound of $M(0.25)$ at B4 < 0.9.

**T2 (OVER-test, generalisation of selection).** $F$ (fresh data) increases with $\rho$: $F(\rho = 4) \ge 0.9$ and $F(\rho = 0.25) \le 3/T$. Pass if both bounds hold. Both rivals $H_A$ and $H_{R1}$ predict a fall in $F$, so T2 does not discriminate them. It separates "sparse but on the wrong token" from "selects the signal". Also reported: $F$ vs the Bayes ceiling.

**T3 (OVER-test, alignment).** $H_{R1}$ predicts $\cos_{\text{score}}(\rho = 0.25) \ge 0.7$ while $\cos_{\text{plant}}(\rho = 0.25) \le 0.3$ (the learned direction follows the training-score SVM, not the truth). $H_A$ predicts both cosines $\le$ 0.5 at $\rho = 0.25$. Scored on lower/upper bounds of the median. $\cos_{\text{true}}$ is reported alongside.

**T4 (UNDER-test, feasibility threshold).** Fraction of seeds with $\mathrm{SVM}_{\text{plant}}$ feasible rises from ~0 to ~1 with $\rho$. Quantitative prediction from a union bound: for a single coordinate with pairwise noise $\mathcal{N}(0, 2)$, strict separation needs $\rho$ ≳ $2\sqrt{\ln(n(T-1))}$. Predicted threshold $\rho_{50}$ = $2\sqrt{\ln(n(T-1))}$ = $2\sqrt{\ln 15872}$ = 6.2 for UNDER-test, within a factor 1.5 (so $\rho_{50}$ in [4.1, 9.3]). Because other coordinates can help, I expect the true threshold to sit at or below this, so I pass the test if $\rho_{50}$ in [4.1, 9.3] and report where in that range. The grid is extended to $\rho = {12, 16}$ for this test only. Also report $\mathrm{SVM}_{\text{score}}$ feasibility (expected ~0 at low $\rho$).
- Dev-informed check on UNDER-dev: predicted $2\sqrt{\ln 3840}$ = 5.7.

**T5 (UNDER-test, sparsity below and above feasibility).** $M(\rho \le \rho_{50}/2) \le 0.7$ at B3 and $M(\rho \ge 2 \rho_{50}) \ge 0.9$ at B3. This is the $H_A$ prediction in the regime where it could hold. If $M$ is high below threshold, $H_{R1}$-style sparsification occurs even without a separating direction (via soft selection).

**T6 (time to sparsify).** Define $t_{90}$ = first step at which $M \ge 0.9$ (right-censored at B4). In OVER-test and UNDER-test, Spearman correlation of median $t_{90}$ against $\rho$ (over the grid, censored values at B4) is $\le$ -0.8. Prediction: lower SNR takes longer to sparsify.

### Descriptive, not tested

- D1: slope of $\cos_{\text{score}}$ versus log10(steps) over the last two decades, per $\rho$; and a fit of $1 - \cos = a/\log t$ versus $a/t^{0.5}$ (Vasudeva: GD vs normalised GD rates).
- D2: dependence on $T$ (8, 16, 32, 64), $\eta$, ridge $\lambda$, $d$ at fixed $n$, $T$, via one-factor-at-a-time sweeps around OVER-dev; secondary decoupled ($a_v$, $a_k$) sweep; per-sample queries.
- D3: margin ratio r versus steps.
- D4: normalised GD as a variant.

## Outcome table (to be filled, including misses)

| Outcome pattern | Reading |
|---|---|
| T1 $H_{R1}$, T3 $H_{R1}$, T2 pass | Attention sparsifies at any SNR on train; the theory describes training; failure is generalisation of selection (memorisation). The "diffuse at low SNR" mechanism is false in this regime. |
| T1 $H_A$, T3 $H_A$ | Fragility at low SNR in the finite-training sense, with the stated budget caveat; check T6 for "slow" vs "never". |
| T4 pass, T5 pass | In the underparameterised regime the SVM threshold is real and sparsity follows feasibility. |
| G1 fails | Stop. Report. |
| D1 shows cos far from 1 at B4 for all $\rho$ | $H_{R2}$ supported for the alignment claim. |
| Mixed | Report as mixed. No single-sentence mechanism claim. |

## Kill criteria

- K1: G1 not reproduced after 3 dev rounds: stop, report.
- K2: SVM solver fails the known-answer tests (hand-checkable 2-token and 3-token instances; reduction to the $p$-QP agrees with a direct $W$-space solve) : fix before any experiment.
- K3: any scored result that differs between CPU float64 and GPU float32 beyond the tolerance logged in tuning for a headline cell: headline numbers use CPU float64 only.
- K4: before Stage 2, if no valid real-data task has $\mathrm{opt}_i$ defined and Att-SVM feasible for $\ge$ 5% of samples at any $T$, report "theory not applicable on this data" and stop the alignment analysis; still report sparsity and baselines.

## Stage 2 and 3 (to be pre-registered by dated amendment BEFORE any real data is read)

Data sources, the SNR proxy, the baselines, splits and the metrics for real data are deferred on purpose: they depend on decisions at STOP-1. Constraints already fixed: strict time-ordered splits, train-only selection, block bootstrap with block length $\ge$ horizon, no trading-edge claim, FI-2010 availability and licence unverified and to be checked and recorded with checksum. Expected result recorded now: near-chance accuracy, Att-SVM mostly infeasible $(d < T-1)$.

## Amendments

### AMENDMENT 1 (2026-12-14, after STOP-1 review, before any code or data)

Reason: user redirected the project from "SNR fragility on returns" to a broader use of Att-SVM. T1 to T6 and G1 are unchanged. Additions only.

**Project structure now:**
- Stage 1 (synthetic, unchanged) plus **Stage 1c, the feasibility phase diagram (headline goal)**.
- Stage 2A: Att-SVM where its assumptions hold (frozen pretrained embeddings, $d \ge T$), as prediction-from-data. Stage 2B: raw returns and lagged features, where $d < T-1$ is expected (applicability stress test). Stage 2C: limit-order-book data, only if the user agrees. Metrics, data and splits for Stage 2 are frozen in AMENDMENT 2 before any real data is read.
- Tool: a convex **selectability test** (see Stage 2).

**Stage 1c: feasibility phase diagram (heavy priority).**
Setting: planted model of `FORMAL_SETUP` with proportional scaling $d$ $\to$ infinity, $\alpha = n/d$ fixed, $T$ fixed, signal amplitude a $(\rho)$ fixed. Object: the boundary $a^*(\alpha, T)$ separating feasible from infeasible $\mathrm{SVM}_{\text{plant}}$. Known pieces: at $T = 2$ and $a = 0$ the constraint vectors $(x_q - x_t)$ are symmetric Gaussian, so Cover's function counting gives a sharp transition at $n/d = 2$. For $a = 0$ and $T > 2$ the transition $\alpha_c(T) < 2$ is expected to decrease with $T$. As $\alpha$ $\to$ infinity at fixed $d$ the boundary should approach the union-bound curve $a \sim 2\sqrt{\ln(n(T-1))}$ used in T4.
Levels, in order; each is a deliverable and a stop point:
- **L1 (guaranteed):** empirical boundary from exact cvxpy feasibility on a grid, d in {50, 100, 200, 400, 800}, finite-size scaling, 50% crossing with bootstrap CIs, for T in {2, 4, 8, 16}.
- **L2 (goal):** a semi-analytic prediction for $a^*(\alpha, T)$ from Gordon's comparison (CGMT) in the style of Candes and Sur (logistic MLE existence) and Thrampoulidis, Oymak, Soltanolkotabi (multiclass), reducing to a low-dimensional deterministic problem solved numerically, or a replica-style calculation if CGMT does not close. Compared with L1.
- **L3 (only if a complete proof exists):** a stated theorem. Otherwise it is called "derived heuristically (CGMT/replica), checked numerically", never "proved".
- Time box: if L2 has no candidate formula after the L1 data exist and one focused derivation attempt, ship L1 with the Cover and union-bound reference curves and say L2 failed.

**Confirmatory family 2 (separate Bonferroni, 3 tests, 98.3% intervals):**
- **F1 (known answer, also a unit test):** $T = 2$, $a = 0$: the empirical 50% transition in $\alpha = n/d$ lies within 0.1 of 2 at $d = 400$ (finite-size shrinkage with $d$ is checked at 100, 200, 400).
- **F2:** for T in {4, 8, 16} and $a = 0$ the $\alpha_c(T)$ estimates are strictly decreasing in $T$.
- **F3:** at $a > 0$, the 50% boundary $a^*(\alpha)$ is nondecreasing in $\alpha$ and, for the largest $\alpha$ at $d = 8$..16 (the T4 regime), stays within the factor 1.5 band of 2 $\sqrt{\ln(n(T-1))}$. If L2 exists: $\lvert a^*_{\text{emp}} - a^*_{\text{theory}} \rvert \le 0.15$ for $\alpha$ in [$\alpha_c$, 8] at $d = 400$. Tolerance fixed now.
Splits: boundary fitting and tolerances are explored on d in {50, 100}; scored on d in {400, 800} and held-out $T$ values $(T = 6, 12)$.

**Direction 4 (warm start) folded in as arms, not as its own claim:**
- D5 (Stage 1): initialise $W(0) = c\, W_{\mathrm{mm}}(\mathrm{opt}^{\mathrm{score}})$ for c in {0, 0.1, 1, 10} ($c = 0$ is the default). Metrics: steps to loss 0.1, final test $F$, cos. Exploratory.
- Stage 2A: "SVM-attention" model whose key-query direction is $p_{\text{mm}}$ fit on train only and never updated, as an extra baseline and as the init for trained attention. Equal tuning effort as the other arms.

**Stage 2 plan (definitions to be frozen in AMENDMENT 2):**
- 2A: tokens = frozen encoder embeddings of words or sentence pieces, $d \ge T$, labels from (i) a text positive control (sentiment) and (ii) financial text with forward-return or sign labels. Questions: does the data-only SVM predict the trained layer's selected tokens and sparsity (rank agreement, top-$k$ overlap), versus a trivial baseline (token-frequency or norm) given equal effort? Requires an encoder model download; ask the user first because it is outside PyPI and the PyTorch index.
- Convex **selectability test**: statistic = $\lVert p_{\text{mm}}\rVert$ (and feasibility) with opt from the train-set score under head $v$, null by label permutation. Calibration on synthetic data: type I error at nominal level (known answer), power curve versus $\rho$, $n$, $d$. Applied to returns as "no selectable lag" or "selectable lag found", with multiple-testing control across assets and horizons.
- 2B expectation recorded: Att-SVM mostly infeasible, selectability test not rejecting, near-chance accuracy.

**Added kill criteria:**
- K5: the selectability test fails its type I error calibration on synthetic null data: do not apply it to real data.
- K6: 2A prediction from SVM does not beat the trivial token-frequency or norm baseline: report a null, do not call it a diagnostic.

**Claims policy for the "impressive" goal:** nothing is called a result about financial markets or a trading edge. The phase diagram is a result about the attention-SVM model on Gaussian data only. A real-data statement needs the controls above.

### AMENDMENT 2 (2026-12-14, after G1 dev tuning)

Ordering disclosure: this amendment was meant to be committed before the first scored run. A script error (Windows codepage) left it unwritten, so the first scored G1 run (`results/test_g1.json`, test seeds 1000..1019) executed before this text existed on disk. The step size it used ($\eta = 2.0$) was fixed from dev results only and is the one named below; no test number influenced the choice.

1. **Step-size rule clarified.** "Largest $\eta$ with monotone training loss" is replaced by: the largest grid value below the smallest $\eta$ whose per-step training loss is non-monotone on any dev seed. Reason: round 2 found $\eta = 128$ monotone on all seeds yet degenerate (median margin ratio -0.39, $F = 0.969$); the literal rule would select it. Loss is traced every step. Selected $\eta = 2.0$ ($\eta = 4$ breaks on seed 3). The three rounds used grids that differ from the planned four values because the first grid did not bracket the instability; see `results/TUNING_LOG.md`. Tuning budget (3 rounds) is spent.
2. **Observation from dev, not a result; changes no prediction.** At $\rho = 4$ on OVER-dev, the planted token equals the score-argmax token for every sample in only 12 of 40 runs. Median $\cos_{\text{plant}}$ rises with steps (0.976 to 0.983) while median $\cos_{\text{score}}$ stays near 0.826 and does not rise. GD follows the planted token's SVM; the score-argmax SVM is a different target when noise tokens outscore the planted one. This is the theory's locally-versus-globally optimal token distinction (2306.13596 Section 2.2). Consequence: G1 is scored as pre-registered on $\cos_{\text{score}}$ and I also report $\cos_{\text{plant}}$. T3's $H_{R1}$ branch (direction follows $\mathrm{SVM}_{\text{score}}$ at low $\rho$) now looks less likely. The prediction stays as registered; I expect to miss it if the pattern holds.

### AMENDMENT 3 (2026-12-14, after the OVER-dev SNR sweep, before any scored sweep)

1. **Correction of a premise.** `FORMAL_SETUP`, $\mathrm{PRIOR}_{ART}$ and the regime table said Att-SVM is generically feasible when $d \ge \max(T-1, n)$. That result (2308.16898 Theorem 1) is for the full $d \times d$ matrix $W$ with sample-specific queries $z_i$. With the **fixed query $z$ used here**, the constraints depend on $W$ only through $p = W$ $z$, a single vector in $\mathbb{R}^d$, so feasibility needs roughly $n(T-1)$ constraints to fit in $d$ dimensions and is governed by $\alpha_T$ = $n(T-1)/d$ and by the signal, exactly the object of Stage 1c. OVER and UNDER are kept only as labels. Their $\alpha_T$: OVER-dev 7.5, OVER-test 11.5, UNDER-dev 240, UNDER-test 496. Neither is "generically feasible". Per-sample queries (Stage 1b) are where the theorem's condition applies.
2. **Feasibility is reported per run.** $\mathrm{SVM}_{\text{plant}}$ and $\mathrm{SVM}_{\text{score}}$ feasibility are logged for every run and all cosine statistics are computed on feasible runs only, with the number of feasible runs reported next to each. A cosine is never imputed.
3. **T3 applicability rule.** T3 is scored on the feasible runs at $\rho = 0.25$. If fewer than 10 of 20 test seeds have $\mathrm{SVM}_{\text{score}}$ feasible at $\rho = 0.25$, T3 is recorded as **not testable (theory inapplicable)** and that is itself the finding for that regime.
4. **Tuning budget is per regime.** The 3-round budget of HYPOTHESES.md applies to each (n, T, d) dev regime separately: OVER-dev is spent ($\eta = 2.0$). UNDER-dev gets its own 3 rounds under the AMENDMENT 2 rule. The same $\eta$ is used for all $\rho$ within a regime; non-monotone loss at any scored $\rho$ is reported, not fixed.
5. **Dev observations (OVER-dev, 10 seeds, 1e5 steps, $\eta = 2.0$; not results, no prediction changed):** train top-token mass $M = 1.0$ at every $\rho$ from 0.1 to 8 (50 to 75 steps to $M \ge 0.9$ at $\rho \le 2$, 1 to 5 steps at $\rho \ge 4$). Fresh-data selection $F_{\text{test}}$ is near chance $1/16$ for $\rho \le 1$ (0.06 to 0.09), 0.28 at $\rho = 2$, 0.91 at $\rho = 4$. $\mathrm{SVM}_{\text{plant}}$ feasible in $0/10$ seeds at $\rho \le 0.25$ and $10/10$ at $\rho \ge 2$. $\mathrm{SVM}_{\text{score}}$ feasible in $1/10$ at $\rho \le 0.25$, $0/10$ at $\rho = 0.5$. These point to $H_{R1}$ on T1 and T2 passing, T3 untestable at low $\rho$, and T6 (lower SNR sparsifies slower) failing in direction because low-$\rho$ sparsification is not slow in this regime. The scored test run decides, not these dev numbers.
6. **T6 resolution.** $t_{90}$ is read off the snapshot grid 1, 2, 5, 10, ... (1e6), so it is resolved to a 1-2-5 step, not exactly.

### AMENDMENT 3a (2026-12-14, correction to AMENDMENT 3 item 5, before any scored sweep)

Item 5 said T6 "fails in direction" on dev. That is wrong. Dev $t_{90}$ by $\rho$ (0.1, 0.25, 0.5, 1, 2, 4, 8) was 75, 50, 50, 50, 50, 5, 1 steps: it falls as $\rho$ rises, which is the direction T6 predicts (Spearman against $\rho$ negative). What dev shows is that the effect is a matter of tens of steps, not "slow" in any practical sense, so T6 will likely pass on direction while saying little about fragility. Nothing else in item 5 changes.

### RESULTS 1 (2026-12-14): OVER-test scored sweep, 20 seeds, B4 = 1e6 steps, $\eta$ 2.0, float64 CPU
Source: `results/over_score.json` (from `scripts/06_score_over.py`), 99.17% percentile-bootstrap CIs on medians. Written after scoring; the predictions above were fixed earlier.

| Test | Outcome | Numbers |
|---|---|---|
| T1 | $H_A$ rejected; $H_{R1}$ prediction holds (sparsify at any SNR) | median train $M(0.25, B4) = 0.99999$, CI [0.99999, 0.99999]. $M(4, B3) = 0.99997$ |
| T2 | **FAIL (near miss)** | $F_{\text{test}}(0.25) = 0.043$, CI upper $0.047 \le 3/T = 0.125$ holds. $F_{\text{test}}(4, B3) = 0.9015$, CI [0.890, 0.919]: lower bound is below 0.9, so the pre-registered rule says fail. B4: 0.898, CI [0.886, 0.916], also fail. Point estimate is at the threshold, not far under it |
| T3 | **Not testable** (pre-registered applicability rule) | $\mathrm{SVM}_{\text{score}}$ feasible in $0/20$ seeds at $\rho$ 0.25 ($\mathrm{SVM}_{\text{plant}}$ also $0/20$). $\cos_{\text{true}}(0.25) = 0.03$, CI [-0.04, 0.09] |
| T6 (OVER half) | **FAIL** | Spearman(median $t_{90}$, $\rho$) = $-0.74 > -0.8$ required. Median $t_{90}$ by $\rho$: 50, 75, 100, 50, 50, 5, 1 (grid-resolution values, snapshot grid 1-2-5). Falls at high $\rho$, flat and non-monotone at low $\rho$. UNDER half pending |

Other observations (descriptive): train $M ~ 1$ at every $\rho$ and the training loss is monotone at $\eta$ 2.0 (see $\mathrm{loss}_{\text{monotone}}$ counts in the JSON). Fresh-data selection $F_{\text{test}}$ is near chance ($1/T = 0.042$) for $\rho \le 1$, 0.22 at $\rho$ 2, 0.90 at $\rho$ 4, 1.0 at $\rho$ 8. Test accuracy is 0.50-0.52 for $\rho \le 1$, 0.61 at $\rho$ 2, 0.96 at $\rho$ 4. $\mathrm{SVM}_{\text{plant}}$ feasibility switches on between $\rho$ 1 $(1/20)$ and $\rho$ 2 $(20/20)$; $\mathrm{SVM}_{\text{score}}$ is feasible only from $\rho$ 4.

Reading, per the outcome table: T1 = $H_{R1}$ and T2 near-miss mean attention sparsifies on the training set at every SNR, but selects the signal on fresh data only once $\rho \ge 4$. In this regime "attention degenerates because it stops selecting a token" is false; it picks a token that is not the signal. T3 cannot discriminate $H_A$ from $H_{R1}$ here because the Att-SVM it needs does not exist at low $\rho$. T6 as stated fails; $t_{90}$ uses snapshot-grid resolution (a deviation from the exact first step, which was not logged).

### AMENDMENT 4 (2026-12-14, after RESULTS 1, before any UNDER-regime run)

UNDER-dev step-size tuning plan, fixed before running. Regime $n=256$, $T=16$, $d=8$, dev seeds 0..9, 1e5 steps, float64 CPU, loss traced every step. The step size must be one value per regime, so it is tuned at two $\rho$ values, $\rho = 1$ (below the predicted UNDER threshold ~5.7) and $\rho = 8$ (above it), and chosen by the AMENDMENT 2 rule applied to both: the largest grid value below the smallest $\eta$ that is non-monotone or non-finite on any dev seed at either $\rho$. Round 1 grid {0.5, 2, 8, 32}; rounds 2 and 3 only to bracket or refine, logged in `results/TUNING_LOG.md`. A grid value is also rejected if its median margin ratio on feasible dev seeds is negative (the degenerate-monotone case seen at OVER $\eta=128$). Budget: 3 rounds, then the last bracketed value stands. UNDER-test is not run before $\eta$ is fixed. Also recorded: RESULTS 1 shows the dev reading of T6 (AMENDMENT 3a) did not carry to test, where Spearman was -0.74; dev $t_{90}$ was a poor predictor because both dev and test differences at low $\rho$ are 25-50 step noise on a 1-2-5 grid.

### AMENDMENT 4a (2026-12-14, after UNDER-dev round 1, before any UNDER-test run)
UNDER step size fixed at $\eta = 8.0$ by the AMENDMENT 4 rule ($\eta = 32$ non-monotone on all 10 dev seeds at $\rho = 1$; 0.5, 2, 8 monotone at both $\rho$). UNDER-test grid: $\rho$ {0.1, 0.25, 0.5, 1, 2, 4, 8, 12, 16}, 20 seeds 1000..1019, B4 = 1e6 steps. Dev observation (not a result, no prediction changed): at $\rho = 1$ the three small step sizes agree exactly, so GD reaches the finite minimiser, with median train $M = 0.67$. In UNDER below the feasibility threshold, attention is not forced to a single token, which is the regime where $H_A$ could hold.

### AMENDMENT 5 (2026-12-14, before any real data is read; Stage 2 and 3 additions)

1. **Selectability gate (Stage 2, arm 2D).** Per window, solve the Att-SVM feasibility LP on frozen-embedding tokens (and on the controls: random projection, one-hot). If feasible use hard selection by the SVM direction; if not, fall back to pooling or the MLP baseline. Arms: always-attention, gated, MLP, pooling, SVM-attention without gate. Equal tuning effort per arm; dev and test splits as in the main protocol. Predictions: P1 the feasible fraction on raw returns is below 5% (this triggers K4 for the alignment analysis; sparsity and baselines still reported); P2 on frozen sentence embeddings the gate's feasibility flag predicts which windows attention beats the MLP on better than a label-permutation null (AUC); P3 gated is not worse than the better of attention and MLP by more than the bootstrap CI. Kill: if P2 AUC is inside the permutation null band, report "feasibility does not predict where attention helps" and stop that arm. A soft-margin version of the SVM is allowed only as a labelled variant outside the theorem.
2. **Quantum side study (Stage 3, exploratory, label: simulator only).** A variational circuit, classically simulated by statevector ($\le$ 12 qubits), on the Stage 1 synthetic tasks, compared at equal parameter budget with the classical Att-SVM and softmax models. No advantage claim; the only reportable statement is a measured accuracy or selection difference on the simulator. Hardware or a paid quantum service only with an explicit user yes naming the service and cost. I know of no demonstrated speedup for a QP of this size and data loading costs as much as the classical solve; that is a background belief, not a verified citation, and a literature check precedes any README sentence about it.
3. **Scale and cloud (Stage 3).** Plan in `docs/SCALE_DESIGN.md`. In scope: tier A diagnostic on a frozen open-weights model (user approval needed before any model download or licence check) and small-scale tier $B$ distillation. Out of scope and not to be claimed: replacing attention while training a large model (tier $C$). Job design is shard-per-(regime, $\rho$, seed block), idempotent, container-ready; no cloud use without an explicit user yes naming provider, instance, hours and budget.
4. These additions change none of T1-T6, F1-F3 or G1. Results so far are unaffected.

### AMENDMENT 6 (2026-12-14, before any JEPA code or real data; Stage 3, exploratory, outside the theorem)

JEPA-lite port. Context tokens $x_1$..x_T in $\mathbb{R}^d$, a frozen target embedding $y$ in $\mathbb{R}^d$, a one-layer attention predictor with fixed query $z$ that outputs $\sum_t \mathrm{softmax}(x_t^\top p)_t\, x_t$, and a regression loss $\lVert \mathrm{pred} - y \rVert^2$ (or cosine) in place of logistic loss. The target encoder is frozen, not an EMA, so representation collapse is excluded by construction; this is stated as a limitation, since real JEPAs learn the encoder.
1. **Planted version.** $y$ = planted context token $x_q$ plus noise at SNR $\rho$, same planting and SNR definition as Stage 1, so the same $\rho$ grid and regimes apply. Optimal token = $\mathrm{argmin}_t$ $\lVert x_t - y\rVert$, the analogue of $\mathrm{SVM}_{\text{score}}$. Att-SVM constraints $(x_{\mathrm{opt}} - x_t)^\top p \ge 1$ are used as the analogue; **no theorem covers a regression loss**, so every claim here is empirical and labelled outside the theory.
2. **Predictions.** J1: train attention mass $M$ on the top token is near 1 at every $\rho$ (sparsification not tied to SNR), as in T1, but it is checked, not assumed. J2: fresh-data selection $F_{\text{test}}$ rises with $\rho$ and sits near chance $1/T$ at low $\rho$. J3: $cos(p, \mathrm{SVM}_{\text{opt}})$ at feasible runs exceeds a null built from random directions of equal norm by more than the bootstrap CI; if it does not, the sentence is "the Att-SVM direction is not informative under a regression loss". Kill: J3 inside the null band means no further alignment claims for JEPA.
3. **Time-series JEPA (Stage 2 arm).** Context patches of a return window predict the frozen embedding of the next patch; the selectability gate of AMENDMENT 5 is applied to the predictor's attention. Same dev/test splits, equal tuning for attention, gated, MLP and pooling predictors, baselines and permutation nulls unchanged. K4 still applies: if feasibility is below 5% of windows, alignment is reported as not applicable.
4. **Scale tier A also applies** to a frozen open JEPA checkpoint's predictor, only after the user approves a download and its licence is checked.
5. Changes none of T1-T6, F1-F3, G1. No JEPA result may enter CLAIMS.csv without a result JSON and manifest.

### AMENDMENT 7 (2026-12-14, before any JEPA code): JEPA-SVM limit objects
Derivation and conjectures in `docs/JEPA_SVM.md` (author derivation, unchecked against literature).
1. **J3 revised.** Replaced by case-specific predictions: (a) vertex (noiseless token) targets: $\cos(p_{\mathrm{GD}}, p_{\mathrm{AttSVM}})$ $\ge$ 0.95 on separable instances, for the cross-entropy-style loss $D$ and for squared loss $L$; (b) interior targets: GD on $L$ reaches the moment-matching point of $D$ within 1e-6 relative over 50 random instances; (c) face targets (midpoint of two tokens): direction cos $\ge$ 0.95 to the face-SVM with tie constraints. (d) For the planted-target-plus-noise task, the Att-SVM direction is NOT predicted to be the limit; the prediction is that the moment-matching or face objects fit better than Att-SVM, measured by cosine or $\lVert p\rVert$ error on feasible runs, with a random-direction null. J1 and J2 unchanged.
2. **Kill.** If K-b fails, the interior conjecture is dropped; if K-c fails for squared loss, the heuristic leading-term argument is wrong and the squared-loss vertex claim is dropped (the $D$ loss claim rests on the multiclass max-margin result and is checked separately); if K-d fails, the face conjecture is dropped. Each failure is reported with the instance.
3. **Prior art.** A literature search on exponential-family generalised MLE and attention implicit bias precedes any novelty or contribution sentence. Until then the README says "derived and tested here", nothing more.
4. Code is written after the UNDER-test sweep finishes (CPU contention). Known-answer tests K-a..K-$d$ run before any JEPA experiment on synthetic or real data.

### RESULTS 2 (2026-12-14): UNDER-test scored sweep, 20 seeds, B4 = 1e6 steps, $\eta$ 8.0, float64 CPU
Source: `results/under_score.json` (`scripts/07_score_under.py`), 99.17% bootstrap CIs.

| Test | Outcome | Numbers |
|---|---|---|
| T4 | **Pass, but resolution-limited** | $\mathrm{SVM}_{\text{plant}}$ feasible $0/20$ at every $\rho \le 4$ and $20/20$ at $\rho \ge 8$; $\mathrm{SVM}_{\text{score}}$ identical. $\rho_{50} = 5.66$ (predicted 6.2, accepted range [4.1, 9.3]). The grid jumps from 0 to 1 between 4 and 8, so $\rho_{50}$ is the log-midpoint of that interval and its bootstrap CI is degenerate; the honest statement is "threshold lies in (4, 8]". Stage 1c refines it |
| T5 | **FAIL (near miss at $\rho = 2$)** | $\rho \le \rho_{50}/2 = 2.83$ covers $\rho in {0.1, ..., 2}$. $M(B3) \le 0.7$ holds with upper CI bounds 0.37 to 0.43 for $\rho \le 1$ but at $\rho = 2$ $M = 0.751$, CI [0.685, 0.783], upper bound above 0.7. High side passes: $M = 1.0$ at $\rho$ 12, 16 |
| T6 (UNDER half) | Pass on its own | Spearman = -0.894. Median $t_{90}$ is censored at 1e6 for $\rho \le 2$ (attention never reaches $M \ge 0.9$) and 5, 1, 1, 1 for $\rho \ge 4$. OVER half failed (-0.74), and T6 requires both, so **T6 fails overall** |

Observations: in UNDER, attention does **not** sparsify at low SNR: train $M = 0.27$ to 0.37 at $\rho \le 1$ after 1e6 steps, fresh-data selection $F_{\text{test}}$ is at chance (0.03 to 0.04 against $1/T = 0.031$), accuracy 0.51 to 0.58. This is the fragility $H_A$ describes, and it appears where Att-SVM is infeasible ($0/20$ at every $\rho \le 4$), unlike OVER where the loss could always be driven down by memorising a token. At $\rho = 4$, train $M = 0.98$ and $F_{\text{test}} = 0.95$ while $\mathrm{SVM}_{\text{plant}}$ is infeasible: sparse, correct selection without a separating direction (soft selection), as T5's note anticipated.

**Caveat, reported not fixed (AMENDMENT 3 item 4):** loss is monotone on only 15 to 18 of 20 seeds at $\rho \le 1$, $9/20$ at $\rho = 2$, $1/20$ at $\rho = 4$, and $20/20$ at $\rho \ge 8$. Step size 8.0 was tuned on a smaller dev regime $(n = 256, T = 16)$ and is too large for UNDER-test at mid and low $\rho$, so the low-$\rho$ $M$ values may reflect step-size oscillation as well as the loss landscape. See AMENDMENT 8 for the sensitivity check.

### AMENDMENT 8 (2026-12-14, after RESULTS 2): step-size sensitivity, exploratory
Run UNDER-test at $\eta = 2.0$ (monotone on all dev seeds at $\rho$ 1 and 8) for $\rho in {1, 2, 4}$, same seeds, 1e6 steps. Labelled exploratory: the RESULTS 2 numbers at $\eta = 8.0$ stay as the scored first run and are not replaced. Reading rule fixed now: if $M(\rho = 1, B4)$ at $\eta = 2$ has CI overlapping the $\eta = 8$ CI [0.347, 0.422], the low-$\rho$ non-sparsity is not a step-size artefact; if $M$ rises above 0.9 or the loss is monotone on all seeds and $M$ differs by more than 0.1, the $\eta = 8$ low-$\rho$ numbers are step-size contaminated and T5/T6 UNDER readings are to be called so.

### RESULTS 2b (2026-12-14): AMENDMENT 8 sensitivity, $\eta = 2.0$ (exploratory)
Run for $\rho$ 1 and 2 (20 seeds, 1e6 steps). The $\rho = 4$ run was killed by the system memory reaper (and its orphaned workers stopped by PID); it wrote nothing and was not restarted. Loss is monotone on $20/20$ seeds at both $\rho$ at $\eta = 2.0$. Compared seed by seed with the $\eta = 8.0$ scored run: $\rho = 1$ max $\lvert dM \rvert$ = 0.0095, max $\lvert \mathrm{dF}_{\text{test}} \rvert$ = 0.001; $\rho = 2$ max $\lvert dM \rvert$ = 6e-14, $\lvert \mathrm{dF}_{\text{test}} \rvert$ = 0. Medians: $M = 0.365$ ($\rho$ 1), 0.751 ($\rho$ 2), identical to $\eta = 8.0$. By the rule fixed in AMENDMENT 8, the low-$\rho$ non-sparsity in UNDER is **not a step-size artefact**: both step sizes reach the same finite minimiser, and the non-monotone steps at $\eta = 8.0$ are transient oscillation. T5 stays failed ($\rho = 2$ near miss) and T6 stays failed overall. $\rho = 4$ at $\eta = 2.0$ is untested. The $\rho = 2$ manifest shows dirty = True only because the $\rho = 1$ result file was untracked.

### AMENDMENT 9 (2026-12-14, before any scored Stage 1c run): L2 for $a = 0$ and the scored protocol

**Disclosure of order.** The dev scan ($d = 50$ and 100, dev seeds, T in {2, 4, 6, 8, 12, 16}, $a = 0$) was run first and gave 50% crossings $\alpha_{50} = 2.01$, 0.928, 0.686, 0.570, 0.459, 0.397 ($d = 100$; $d = 50$ within 2.5%). The formula below was derived after seeing these, but it has no fitted parameter: it comes from conic kinematics and is checked against Cover's $T = 2$ value of 2. The scored test ($d = 400$, 800, test seeds) has not been run.

**Derivation (sketch, author; not checked against the literature).** At $a = 0$, for fixed $p$ the scores $s_{it} = x_{it}^\top p$ are iid $N(0, \lVert p\rVert^2)$ across samples and tokens, and $p \mapsto S = G p$ with $G$ an $(nT \times d)$ Gaussian matrix, so the achievable score matrices form a uniformly random $d$-dimensional subspace $L$ of $\mathbb{R}^{nT}$. $\mathrm{SVM}_{\text{plant}}$ is feasible iff $L$ meets the cone $K = C^n$ nontrivially, where $C$ = $\{s \in \mathbb{R}^T : s_q \ge s_t\ \forall\, t \ne q\}$. By the approximate kinematic formula (Amelunxen, Lotz, McCoy, Tropp 2014) a random $d$-dim subspace meets a convex cone $K$ with $d + \delta(K) > nT$ w.h.p. and misses it with $d + \delta(K) < nT$, $\delta$ = statistical dimension, which is additive over the product: $\delta(K) = n\,\delta(C)$. Hence feasible iff $\alpha = n/d$ < $\alpha_c(T) = 1/(T - \delta(C)) = 1/\delta(C^\circ)$, where $C^\circ$ is the polar cone, generated by the T-1 vectors $e_t - e_q$ (pairwise inner product 1, squared norm 2). $\delta(C^\circ) = \mathbb{E}\lVert \Pi_{C^\circ} g \rVert^2$ for $g \sim \mathcal{N}(0, I_T)$, computed by Monte Carlo with non-negative least squares (script `scripts/09_cone_delta.py`, 400,000 draws, fixed seed). Checks: $T = 2$ gives $\delta = 1/2$ and $\alpha_c = 2$ (Cover). The 20,000-draw preview gave $\alpha_c = 1.994$, 0.917, 0.681, 0.569, 0.458, 0.396 for $T = 2$, 4, 6, 8, 12, 16.

**Scored protocol (fixed now).** Test seeds 1000.. (seed0 = 1000), d in {400, 800}, T in {2, 4, 8, 16} and held-out T in {6, 12}, $a = 0$, 9-point $\alpha$ grids spanning 0.85 to 1.15 times the predicted $\alpha_c$, reps = 100 at $d = 400$ and 40 at $d = 800$ if a $d = 800$ LP takes over 10 s (else 100). Estimate $\alpha_{50}$ by linear interpolation of the feasible fraction and a 98.3% percentile bootstrap over reps (family F1-F3, 3 tests).
- F1: $T = 2$, $\lvert \alpha_{50} - 2 \rvert$ $\le$ 0.1 at $d = 400$ (unchanged).
- F2: $\alpha_{50}$ strictly decreasing across T in {4, 8, 16} (unchanged), and across all six $T$.
- L2 check: $\lvert \alpha_{50} - 1/\delta(C^\circ_T) \rvert$ $\le$ 0.04 $\alpha_c$ for every $T$ at $d = 400$ and $d = 800$. This tolerance is set now. Failure means the kinematic formula is wrong for finite $d$ at that $T$ and is reported with the numbers.
- $a > 0$ is not covered by this formula (the key-coordinate shift breaks the uniform-subspace argument); it is the next L2 attempt, time-boxed to one focused derivation after the $a = 0$ scored results exist.

### AMENDMENT 9b (2026-12-14, before any scored Stage 1c run): $d = 800$ cost forces a smaller protocol
Timing (not a result): one feasibility LP at $d = 800$, $T = 16$, $n = 320$ took about 290 s under load (default HiGHS, 3 parallel workers); at $d = 400$ it takes 3 to 7 s, roughly cubic in $d$. The AMENDMENT 9 $d = 800$ protocol (40 reps, 9 points, six $T$) is therefore infeasible. Changes, fixed now, solver unchanged:
- $d = 400$: T in {2, 4, 6, 8, 12, 16}, 9-point grid at 0.85 to 1.15 times the AMENDMENT 9 predicted $\alpha_c$ (from `results/phase_theory_a0.json`), 100 reps, seed0 = 1000.
- $d = 800$: T in {2, 4, 8, 16}, 7-point grid at {0.90, 0.95, 0.98, 1.00, 1.02, 1.05, 1.10} times predicted $\alpha_c$, 30 reps, seed0 = 1000. Its bootstrap CIs will be wide; the 0.04 tolerance is judged on the point estimate and the CI is shown.
- Held-out $T = 6$, 12 are scored at $d = 400$ only.
Everything else in AMENDMENT 9 stands. Per-file manifests may show dirty = True because earlier outputs of the same batch are untracked while later ones run; code is unchanged.

### RESULTS 2c (2026-12-14): $\eta = 2.0$ sensitivity at $\rho = 4$ (completes AMENDMENT 8)
The $\rho = 4$ run was rerun with 4 workers after the earlier kill. Loss monotone on $20/20$ seeds. Median $M = 0.9824$ ($\eta$ 2.0) against 0.9833 ($\eta$ 8.0), median $F_{\text{test}}$ 0.9513 against 0.954; per-seed max $\lvert dM \rvert$ = 0.017, max $\lvert \mathrm{dF}_{\text{test}} \rvert$ = 0.009. Same conclusion as $\rho$ 1 and 2: the UNDER-test low and mid-$\rho$ behaviour is not a step-size artefact. T5 and T6 readings are unchanged.

### AMENDMENT 9c (2026-12-14, before any $d = 800$ result): $d = 800$ shards run on the desktop CPU
Azure was evaluated and dropped: the student subscription is locked to five regions and the only creatable 4-vCPU sizes were older or burstable (see docs/$\mathrm{SCALE}_{DESIGN}$.md); nothing was created there except two resource-provider registrations. The $d = 800$ shards of AMENDMENT 9b (T in {2, 4, 8, 16}, 7-point grid, 30 reps, seed0 = 1000, same predicted $\alpha_c$ grid) run on the desktop (Windows 11, 12 logical CPUs, 32 GB, no GPU used, scipy 1.18.1 HiGHS, same as main). Cross-machine check done before any $d = 800$ run: the main machine's $d = 400$, $T = 8$ cell (seed0 = 1000, the 9 grid points) was reproduced on the desktop for 10 reps: 90 of 90 feasibility flags identical (`results/desktop/phase_parity_T8_d400.json`, SHA256 b5b41c74b6bc0eaf...). Feasibility is a deterministic LP outcome, so the tolerance is exact equality. The $d = 800$ manifests record host Akshith (desktop) and torch 2.14.1+cu126 (unused by the LP). The $d = 400$ scored runs stay on the main machine. If any $d = 800$ headline number is used in the README it is labelled "desktop, flag-parity checked at $d = 400$".

### AMENDMENT 10 (2026-12-14, before any code for it): quantum resource counts and structured solvers (Stage 3, exploratory)

Step 0, before any code: a literature check (quantum perceptron and sublinear quantum training of linear and kernel classifiers, quantum LP/SDP solvers and their query lower bounds, dequantization, quantum kernel concentration, quantum transformer block-encoding). Nothing below is cited until that check is done; the statements here are the author's recollection.

**Claims policy.** No exponential speedup is claimed. Recollection: unstructured search has a Theta($\sqrt{N}$) quantum query bound and sublinear quantum LP/zero-sum-game solvers are polynomial; exponential gains on classical data have mostly been dequantized. Exponential speedup would need exploitable structure; the only candidate here is time-series structure (below), and any such claim needs its own pre-registered test. A "real" speedup means wall-clock (classical tricks) or an exact query count (quantum, labelled as query complexity under a data-access assumption), against the best classical baseline with equal tuning effort.

**Q1: Grover query counts for an Att-SVM perceptron.** On planted instances at feasible $\alpha$ (OVER-like $n$, $T$, $d$ scaled so $N = n(T-1) in {1e3, 1e4, 1e5}$), run the classical perceptron on the constraint rows. At each update record the number of violators $M_k$. Quantum query cost = sum over updates of ceil($c$ $\sqrt{N / M_k}$) with $c = \pi/4$ (exact Grover count, no sim). Classical cost = $N$ per scan. Predictions: (a) the number of updates is at most $\mathbb{R}^2$ $\lVert p\cdot \rVert^2$ (Novikoff), so it diverges toward the boundary $\alpha_c(T)$ of AMENDMENT 9; (b) the query ratio classical/quantum is at least 3 at $N$ $\ge$ 1e4 for $\alpha \le 0.5$ $\alpha_c$ and shrinks toward 1 as $\alpha \to \alpha_c$ (violators become rare only late, so cost is dominated by the tail). Kill: ratio below 1.5 at every tested $N$ means no resource advantage and is reported.

**Q2: classical structured tricks, measured (these can be real now).**
- (a) Constraint generation: solve the QP on an active set and add violated constraints found by scanning (this is the step Q1 would accelerate). Prediction: same optimum (relative objective error $\le$ 1e-6) and $\ge$ 5x less wall time than the full QP at $N$ $\ge$ 1e4. Kill: under 2x at $N$ = 1e5.
- (b) Lagged-window structure: for tokens that are overlapping windows of one series, scores for all lags are a cross-correlation with $p$, computable by FFT in O(L log L) instead of O(L d); with a stationary kernel the Gram matrix is block-Toeplitz and its matvec costs O(N log N) with O(N) memory, removing the $N^2$ wall of the cost table. Prediction: matches the dense matvec to 1e-10 relative error, with fitted scaling slope within 1.2 of $N$ log $N$ over $N$ from 1e3 to 1e6. Kill: slope above 1.5.
- (c) Margin-preserving random projection: projecting to $k = c$ log $N / \gamma^2$ dimensions preserves separability with high probability; $k$ diverges as $\gamma \to 0$ at the boundary. Prediction: feasibility agrees with the full problem in $\ge$ 95% of instances at $k = 8$ log $N / \gamma^2$ ($\gamma$ from the full-dimension solution). Kill: below 80%.

**Q3: the "geometry of tensors" idea.** Not specified; no work starts until the source is named by the user.

### AMENDMENT 10a (2026-12-14): Q3 source identified and read
The user named the source: "Euclidean geometry in the asymptotic spectrum of tensors", OpenAI, November 24, 2026 (86 pages, github.com/openai/math preprints). Read: abstract, introduction (Theorem 1.1, Theorem 1.2), related work and proof outline, plus a keyword scan of the full text. Not read: the proofs in Parts I to III. Findings: the paper is algebraic complexity (Strassen's asymptotic spectrum, spectral flats, prices of tensors placed in a Hilbert space; applications named are arithmetic-circuit lower bounds, a sunflower bound, Fourier transforms, integer multiplication, matrix multiplication). The text never mentions attention, softmax, neural networks, machine learning, SVMs or kernels as models; "quantum" appears only as "quantum functionals" (a term from tensor mathematics, not quantum computing). It gives lower bounds, not algorithms. The one contact point: a shared bit among sites costs the mean width of their convex hull, $W(S) = $$\sqrt{2\pi}\,\mathbb{E}\max_{s \in S} \langle g, s\rangle$ for Gaussian g, which is a Gaussian width, the same type of quantity as the statistical dimension behind AMENDMENT 9 and the union bound in T4. This is an analogy of ingredients, not a theorem about attention. Consequence: no speedup or algorithm is derived from this paper, and none is claimed. Any test of "Gaussian width of the token set predicts selectability" would be new exploratory work, to be pre-registered before running.

### RESULTS 3 (2026-12-14): Stage 1c scored at $d = 400$ ($a = 0$, 100 reps, seed0 = 1000, main machine)
Source: `results/phase_score_d400.json` (`scripts/10_score_phase.py`), 98.3% bootstrap CIs over reps. The $d = 800$ part (AMENDMENT 9b, desktop, 30 reps) is still running and will be reported separately.

| $T$ | $\alpha_{50}$ $(d = 400)$ | 98.3% CI | predicted $1/\delta$ | relative error |
|---|---|---|---|---|
| 2 | 1.990 | [1.976, 2.009] | 2.000 | -0.5% |
| 4 | 0.921 | [0.916, 0.928] | 0.924 | -0.4% |
| 6 | 0.682 | [0.675, 0.688] | 0.679 | +0.6% |
| 8 | 0.566 | [0.558, 0.574] | 0.570 | -0.7% |
| 12 | 0.459 | [0.455, 0.463] | 0.458 | +0.3% |
| 16 | 0.397 | [0.394, 0.400] | 0.399 | -0.5% |

- **F1: pass.** $\lvert \alpha_{50}(T = 2) - 2 \rvert$ = $0.010 \le 0.1$.
- **F2: pass.** $\alpha_{50}$ strictly decreasing across $T = 4$, 8, 16 and across all six $T$.
- **L2 check at $d = 400$: pass.** All six within the pre-registered 4% (the largest error is 0.7%). $T = 6$ and $T = 12$ are held-out values for the dev scans. Every predicted value lies inside or within a half-width of the CI.
- The formula was derived after seeing the $d = 50$ and $d = 100$ dev scans and has no fitted parameter (AMENDMENT 9). A pass at $d = 400$ on fresh seeds is not evidence against that order of events, but it is evidence the formula is not a fit to those scans.
- Scope: $a = 0$ only. F3 (signal $a > 0$) is untested, and the derivation does not cover it.

### RESULTS 3b (2026-12-14): Stage 1c scored at $d = 800$ ($a = 0$, 30 reps, seed0 = 1000)
Source: `results/phase_score_d800.json`. $T = 2$ and 4 ran on the main machine (host MSI), $T = 8$ and 16 on the desktop (AMENDMENT 9c; copied back with matching SHA256). Each file keeps its own manifest. 98.3% bootstrap CIs over 30 reps (wide, as pre-announced in AMENDMENT 9b). Duplicate runs of the other machine's shards were started by the two drivers and stopped before completion; no duplicate result was read.

| $T$ | $\alpha_{50}$ $(d = 800)$ | 98.3% CI | predicted | relative error |
|---|---|---|---|---|
| 2 | 1.988 | [1.956, 2.016] | 2.000 | -0.6% |
| 4 | 0.918 | [0.912, 0.926] | 0.924 | -0.7% |
| 8 | 0.566 | [0.558, 0.574] | 0.570 | -0.7% |
| 16 | 0.398 | [0.391, 0.404] | 0.399 | -0.3% |

F1 passes ($\lvert 1.988 - 2 \rvert$ = $0.012 \le 0.1$). F2 passes (strictly decreasing). The 4% formula check passes for all four $T$. $d = 400$ and $d = 800$ estimates agree within their intervals, so no finite-size drift is visible between them. Nothing was missed on the $a = 0$ boundary. F3 (nonzero signal) remains untested.

### AMENDMENT 11 (2026-12-14, before any scored F3 run): feasibility boundary with signal (F3, L2 attempt)

**Disclosure of order.** The formula below was derived, then checked on dev seeds at $d = 100$ ($T = 4$ and 8, $\rho in {0.5, 1, 2}$, 100 reps, `results/phase_dev_f3/`). With an 8,000-draw Monte Carlo the empirical/predicted ratios were 0.993, 1.000, 1.052 $(T = 4)$ and 0.977, 0.997, 1.027 $(T = 8)$. The predictions below use 60,000 draws and a finer step grid; the $T = 6$, $\rho = 1.5$ and $T = 12$, $\rho = 1$ cells were not scanned in dev (held out).

**Derivation (sketch, author; unchecked against the literature).** Planted key amplitude $\rho$ adds $\rho$ to the key coordinate (coordinate 1) of the planted token. The value coordinate carries the label sign, so it cannot help consistently (its coefficient is a negligible fraction of a unit vector as $d$ grows). With $\lVert p\rVert = 1$ and $p_1 = c$, the constraint rows give scores $(g_q - g_t)^T u \sqrt{1 - c^2} + c (\xi_q - \xi_t) + \rho c$, where g is the d - 1 other coordinates and $\xi$ the key-coordinate Gaussians. Conditioning on $\xi$, feasibility is a Gaussian-matrix problem with offsets $\beta_t = c (\rho + \xi_q - \xi_t) / \sqrt{1 - c^2}$. Gordon's comparison with the support function of the offset cone, positive homogeneity, and the law of large numbers over samples give: feasible iff $\alpha\, \mathbb{E}\lVert \Pi_{C^\circ}(g - B_\tau) \rVert^2 < 1$ for some $\tau = c / \sqrt{1 - c^2} \ge 0$, where $C^\circ$ is the cone generated by $e_t - e_q$, $g \sim \mathcal{N}(0, I_T)$ and $(B_\tau)_t = \tau (\rho + \xi_q - \xi_t)$ for $t \ne q$, $(B_\tau)_q = 0$. Hence


$$\alpha_c(\rho, T) = \frac{1}{\min_{\tau \ge 0} \mathbb{E}\,\lVert \Pi_{C^\circ}(g - B_\tau) \rVert^2}.$$


At $\rho = 0$ the minimum is at $\tau = 0$ and this is the AMENDMENT 9 formula. $\rho$ $\to$ infinity gives $\alpha_c$ $\to$ infinity. This is a CGMT-style heuristic: the exchange of limits and the concentration steps are not proved, so it is "derived heuristically (CGMT), checked numerically", never "proved" (the L3 rule).

**Predictions (60,000 draws, `results/f3_theory_T*_rho*.json`, `scripts/11_f3_theory.py`).**
| $T$ | $\rho$ | predicted $\alpha_c$ |
|---|---|---|
| 4 | 0.5 | 0.9873 |
| 4 | 1 | 1.2095 |
| 4 | 2 | 2.704 |
| 8 | 0.5 | 0.6012 |
| 8 | 1 | 0.7152 |
| 8 | 2 | 1.4625 |
| 6 | 1.5 (held out) | 1.1727 |
| 12 | 1 (held out) | 0.5622 |

**Scored protocol (fixed now).** $d = 400$, test seeds (seed0 = 1000), a 9-point $\alpha$ grid at 0.85 to 1.15 times the prediction, 60 reps per point, main machine, a (here $\rho$) as listed, key and value amplitudes both $\rho$ as in Stage 1. Estimate $\alpha_{50}$ as in AMENDMENT 9 with 98.3% bootstrap CIs.
- F3a: for every cell $\lvert \alpha_{50} - predicted \rvert$ $\le$ 5% of predicted. (Looser than the 4% of the $a = 0$ case because the formula has one more heuristic step; dev errors after the refined computation are not yet known.)
- F3b: for each $T$, $\alpha_{50}$ is strictly increasing in $\rho$ across the cells run ($T = 4$ and 8: three values each).
- F3c: the original F3 clause about the UNDER regime is met by RESULTS 2 ($\rho_{50}$ interpolated at 5.66, bracketed in (4, 8], prediction band [4.1, 9.3]).
- The original F3 tolerance in $\rho$ units (0.15) and the $\alpha$ range up to 8 are replaced by the relative tolerance above and the $\alpha$ range around each boundary, because a $d = 400$ LP at $\alpha = 8$ and $T = 16$ is too costly. The two held-out cells test the formula off the dev cells.
Kill: if more than two of eight cells miss 5%, the formula is reported as not confirmed for nonzero signal and README keeps only the $a = 0$ claim.

### AMENDMENT 12 (2026-12-14, before any real data is read): Stage 2B, raw daily returns

Scope. Stage 2B only: next-day direction from a window of past daily OHLCV, with Yahoo data via the PyPI package `yfinance`. Stage 2A (frozen text embeddings) needs a model download and Stage 2C (order-book data) needs the user's choice; neither starts under this amendment. No claim here is about a trading edge. Survivorship: tickers are current large-cap constituents with history from 2009, so returns are biased upward and the label balance is not a market statement.

**Data and splits (fixed now).**
- Daily OHLCV 2009-06-01 to 2024-12-31, adjusted by Yahoo, saved under `data/` (gitignored, not redistributed; SHA256 of each file recorded in the result manifests). Yahoo can revise history, so a refetch may differ; the checksums say which version was used.
- Dev tickers (20): AAPL MSFT JPM XOM JNJ PG KO WMT PFE INTC CSCO ORCL IBM GE $T$ VZ MRK PEP HD MCD. Test tickers (20, disjoint): AMZN GOOGL V MA UNH CVX BAC WFC DIS NKE ABT TMO COST CMCSA ADBE TXN QCOM LOW MDT HON.
- Dev: train 2010-01-01 to 2015-12-31, validate 2016-01-01 to 2018-12-31, dev tickers. Test: refit on test tickers over 2010-01-01 to 2018-12-31 with the dev-chosen hyperparameters, score once on 2019-01-01 to 2024-12-31 with no refit. A sample dated $t$ uses only data up to $t$; the label is the sign of log($C_{t+1}/C_t$); the sample's label date must precede its split boundary (one day embargo). Samples with zero next-day return are dropped.
- Tokens: the last $T = 20$ trading days, each a $d = 5$ vector: log($C_t/C_{t-1}$), log($H_t/L_t$), log($C_t/O_t$), log($O_t/C_{t-1}$), and a 60-day trailing $z$-score of log volume. Features are standardised with the training-window mean and standard deviation, pooled over tickers.

**Arms (equal tuning: 6 configurations each on the dev validation log loss, same dev tickers and windows).**
A1 attention in the theory form (fixed head on the return feature, fixed query on the range feature, $p$ in $\mathbb{R}^5$ trained by full-batch GD with logistic loss, step size and ridge in a 3 $x$ 2 grid); A2 attention with learned head, bias and $p$ (Adam; learning rate 3 $x$ weight decay 2); B1 mean-pooled tokens + logistic regression; B2 flattened window + logistic regression; B3 MLP (64 hidden units) on the flattened window; baseline $M$ = majority class of the training window. B1 to B3 and A2 use the same Adam grid (3 learning rates $x$ 2 weight decays) and the same epoch budget as A2.

**Predictions (set before looking; my probabilities in brackets).**
- R1 (accuracy): no arm beats the majority baseline on the test window by more than 1 percentage point; the 99% CI (Bonferroni over the 5 arms A1, A2, B1, B2, B3) of accuracy minus baseline includes 0 for every arm [75%]. Month-block bootstrap, 10,000 resamples, resampling calendar months across tickers. A failure means an arm shows an edge on this window and is reported with the survivorship caveat.
- R2 (selectability, the K4 check): for batches of $n_b in {1, 2, 3, 4, 6}$ test-window samples with the target token opt = $\mathrm{argmax}_t$ $y$ $v^T$ $x_t$ ($v$ on the return feature), the fraction with a feasible Att-SVM, over 400 random batches per size, matches a Gaussian null (iid standard normal tokens with the same $T$ and $d$, same label rule) within 0.10 absolute at every $n_b$, and matches label-permuted real data within 0.10 [70%]. 99% Wilson intervals (5 sizes). The Gaussian null is the reference because the AMENDMENT 9 formula says what random tokens give; real tokens are heavy-tailed and autocorrelated, so a deviation is plausible [30%]. If the real curve sits above the null by more than 0.10 anywhere, the finding is "real return tokens are more selectable than Gaussian ones" and is reported as such.
- R3 (sparsity): the A1 model trained on the test training window has median top-token attention mass at most 0.5 on the test samples and within 0.10 of a control trained on permuted labels [70%].
- R4 (no attention-specific effect): A1 and A2 test accuracy is not above the best of B1 to B3 by more than 1 point [75%].
Kill: K4 does not trigger because the Att-SVM is feasible for small batches in R2; if feasibility is below 5% at $n_b = 1$, the alignment analysis is not run and R1, R3, R4 are still reported.

### RESULTS 4 (2026-12-14): Stage 2B scored once (AMENDMENT 12)
Source: `results/stage2b_test.json`, dev tuning `results/stage2b_dev.json`. Test tickers (20), 2019-01-01 to 2024-12-30, 30,099 test samples, 44,964 training samples (2010 to 2018). Majority-class accuracy 0.527 (up-days). One training seed per arm. The first run's manifest showed dirty = True because untracked in-progress F3 files were in the tree. A rerun on a clean worktree at commit 2a923d4 reproduced every metric to within 1e-12, and `results/stage2b_test.json` is now that rerun (dirty = False).

| Arm | Test accuracy | minus majority | 99% month-block CI of the difference |
|---|---|---|---|
| A1 attention, theory form | 0.5167 | -0.0105 | [-0.0214, 0.0006] |
| A2 attention, learned head | 0.5256 | -0.0016 | [-0.0084, 0.0050] |
| B1 mean-pool logistic | 0.5236 | -0.0036 | [-0.0105, 0.0032] |
| B2 flattened logistic | 0.5198 | -0.0074 | [-0.0200, 0.0056] |
| B3 MLP | 0.5079 | -0.0192 | [-0.0403, 0.0018] |

- **R1 passes.** No arm beats the majority baseline; every interval's upper bound is below +0.6 points. Every arm's point estimate is below the baseline. Honest reading: on this window, raw daily OHLCV tokens give no detectable direction signal for any arm, attention included.
- **R4 passes.** A1 is 0.7 points below the best of B1 to B3; A2 is 0.2 points above it. No attention-specific effect.
- **R3 passes.** Median top-token attention mass of A1 is 0.145 against 0.111 for the permuted-label control (uniform would be 0.05, so mildly peaked, nowhere near selecting one token).
- **R2 passes on the pre-registered point rule, with a caveat.** Feasible fraction of the score-argmax Att-SVM (real / Gaussian null / permuted labels): $n_b = 1$: $1.00 / 1.00 / 1.00$; 2: $0.725 / 0.705 / 0.740$; 3: $0.395 / 0.325 / 0.398$; 4: $0.245 / 0.152 / 0.240$; 6: $0.077 / 0.040 / 0.072$. Real minus Gaussian is at most 0.092, inside the 0.10 tolerance but close to it; real is above the Gaussian null at $n_b = 3$, 4 and 6 and the null at $n_b = 4$ lies outside the real curve's 99% Wilson interval [0.194, 0.304]. Real minus permuted-label is at most 0.015. So the labels do not matter for feasibility: the excess over Gaussian is a property of the tokens (heavy tails and dependence), not of any label signal. I had given 30% to a deviation of this kind.
- Not tested here and not claimed: 2A (text embeddings), 2C, any trading edge, robustness to other horizons, tickers or feature sets. Survivorship bias applies (AMENDMENT 12).

### AMENDMENT 11a (2026-12-14, during the scored F3 runs): cells split across two machines
The eight F3 cells are slow on one machine, so the main machine runs them in the order listed in AMENDMENT 11 and the desktop runs them in reverse order; whichever machine finishes a cell first supplies it and the other machine's duplicate is stopped unread. Cross-machine agreement was established beforehand at $d = 400$ (AMENDMENT 9c: 90 of 90 flags identical). Hosts are recorded in each manifest. Seeds, grids and reps are as in AMENDMENT 11, so nothing in the protocol changes.

### NOTE (2026-12-14): notation only
Math in this file and in README.md was converted from plain-text notation to LaTeX (GitHub `$...$` and `$$...$$`). No number, threshold, prediction or sentence was changed; `git diff` shows the conversion as one commit.

### RESULTS 5 (2026-12-15): F3 scored, nonzero signal (AMENDMENT 11, 11a)
Source: `results/phase_score_f3.json` (`scripts/12_score_f3.py`, scored from a clean worktree at commit 2a923d4), raw cells in `results/phase_f3/`. d = 400, 60 reps, 9-point grid at 0.85 to 1.15 times the prediction, seed0 = 1000, 98.3% bootstrap CIs over reps. Cells (4, 0.5), (4, 1), (4, 2), (8, 0.5), (8, 1) ran on the main machine (MSI); (6, 1.5), (8, 2), (12, 1) on the desktop (Akshith). Duplicate runs of the same cells on the other machine were stopped by process id and not read. Cells (6, 1.5) and (12, 1) are the held-out cells.

| T | rho | predicted | alpha_50 | 98.3% CI | relative error |
|---|---|---|---|---|---|
| 4 | 0.5 | 0.9873 | 0.9784 | [0.9708, 0.9873] | -0.9% |
| 4 | 1 | 1.2095 | 1.2030 | [1.1914, 1.2164] | -0.5% |
| 4 | 2 | 2.704 | 2.6716 | [2.6263, 2.722] | -1.2% |
| 6 | 1.5 (held out) | 1.1727 | 1.1662 | [1.1578, 1.1993] | -0.6% |
| 8 | 0.5 | 0.6012 | 0.5957 | [0.5876, 0.6039] | -0.9% |
| 8 | 1 | 0.7152 | 0.7111 | [0.6975, 0.7329] | -0.6% |
| 8 | 2 | 1.4625 | 1.4534 | [1.4406, 1.4747] | -0.6% |
| 12 | 1 (held out) | 0.5622 | 0.5674 | [0.5493, 0.5754] | +0.9% |

- **F3a: pass.** All eight cells are within the pre-registered 5% (largest error 1.2%). Zero misses against a kill limit of more than two. Every prediction lies inside or within a half-width of its CI.
- **F3b: pass.** alpha_50 strictly increases with rho for T = 4 (0.978, 1.203, 2.672) and T = 8 (0.596, 0.711, 1.453).
- **F3c:** met by RESULTS 2 as recorded in AMENDMENT 11.
- Seven of the eight measured values are below the prediction and one is above (mean error about -0.5%). I note this as a possible small bias, not a failure.
- Scope: Gaussian tokens, a fixed query, d = 400 only, one value of the key amplitude per cell. The formula is a heuristic CGMT derivation (AMENDMENT 11); the cells check it numerically and do not prove it. Whether it holds at other d or for correlated tokens is untested.

### AMENDMENT 13 (2026-12-15, theory audit and pre-registered extensions; no code written)

**Disclosure of what was read before writing this amendment.** All prior scored outputs (`RESULTS 1..4`, `results/phase_score_d400.json`, `results/phase_score_d800.json`, `results/stage2b_test.json`) and the four already-completed F3 cells in `results/phase_f3/` and `results/logs/f3_test.log` (`4/0.5`, `4/1.0`, `4/2.0`, `8/0.5`, whose empirical crossings sit within ~0.5% to 1.2% of the AMENDMENT 11 predictions) were inspected before drafting this amendment. Nothing below alters T1-T6, F1-F3, G1, or RESULTS 1-4. All new derivations, extensions, predictions, and kill criteria below are recorded prior to writing any code or running any new experiment for them.

#### 1. Rigorous L3 upgrade of the feasibility phase boundary ($\rho = 0$ and $\rho > 0$)

1. **Closing the boundary-tangency gap at $\rho = 0$ (Farkas polarity).**
   In AMENDMENT 9, applying the kinematic formula to $L \cap K \ne \{0\}$ checks weak intersection and leaves open boundary tangency on $\partial K$ ($C_T$ is not pointed; its lineality space is $\mathbb{R}\mathbf{1}_T$). Instead, since $\mathrm{int}(K) \ne \emptyset$ and $K = C_T^n$ is closed and convex, Farkas/Gordan separation gives exact equivalence with strict Att-SVM feasibility:
   $$L \cap \mathrm{int}(K) \ne \emptyset \iff L^\perp \cap (K^\circ \setminus \{0\}) = \emptyset,$$
   where $K^\circ = (C_T^\circ)^n$ and $C_T^\circ = \mathrm{cone}\{e_t - e_q : t \ne q\} \subset \mathbf{1}_T^\perp$ is pointed and not a subspace ($T \ge 2$). For $d < nT$, $L^\perp$ is Haar-uniform of dimension $nT - d$; for $d \ge nT$, $L = \mathbb{R}^{nT}$ a.s. (and $\alpha = n/d \le 1/T < 1/\delta(C_T^\circ)$ because $\delta(C_T^\circ) < T - 1$). Applying Amelunxen, Lotz, McCoy, and Tropp (2014, Theorem I) directly to $L^\perp$ and $K^\circ$ gives the sharp threshold at $\dim L^\perp + \delta(K^\circ) = nT \iff \alpha_c(T) = 1/\delta(C_T^\circ)$, with transition width $O(\sqrt{T/d})$ in $\alpha$.

2. **Star-cone isotonic structure and large-$T$ scaling of $\delta(C_T^\circ)$.**
   By Moreau decomposition, $\delta(C_T^\circ) = \mathbb{E}[\mathrm{dist}^2(g, C_T)]$ solves isotonic regression on a $T$-node star graph:
   $$\mathrm{dist}^2(g, C_T) = \min_{u \in \mathbb{R}} \left[ (u - g_q)^2 + \sum_{t \ne q} (g_t - u)_+^2 \right],$$
   whose unique root $u^*$ satisfies $u^* - g_q = \sum_{t \ne q} (g_t - u^*)_+$, computable exactly in $O(T \log T)$ per draw via sorting / Pool-Adjacent-Violators without `nnls`. Balancing $(T-1)\mathbb{E}[(Z - u)_+] \approx u$ for large $T$ gives $u_T^2 = 2\ln T - 3\ln(2\ln T) + O(1)$ with $O(1)$ fluctuation variance, yielding
   $$\delta(C_T^\circ) = 2\ln T - 3\ln(2\ln T) + O(1) \quad (T \to \infty).$$
   Thus fixed-query Att-SVM sample capacity decays only logarithmically with context length ($\alpha_c(T) \sim (2\ln T)^{-1}$ asymptotically, with the large negative $\ln\ln T$ correction explaining why $\delta(C_T^\circ) \approx 0.5\text{--}2.5$ across $T \in [2, 16]$), rather than linearly as naive constraint counting $n(T-1)/d$ suggested.

3. **Completing the $\rho > 0$ CGMT proof (symmetry, sign of $p_{\mathrm{key}}$, and compactification).**
   Write $p = (p_{\mathrm{val}}, p_{\mathrm{key}}, \tilde{p}) \in \mathbb{R} \times \mathbb{R} \times \mathbb{R}^{d-2}$ (value coordinate, key coordinate, noise subspace; `VALUE_AXIS=0, KEY_AXIS=1` in `src/attnmargin/data.py`), and define $(\Xi_{\mathrm{key}})_t = -(a_k + \xi_{q,k} - \xi_{t,k})$ and $(\Xi_{\mathrm{val}})_t = -(y a_v + \xi_{q,v} - \xi_{t,v})$ for $t \ne q$ (and $0$ at $q$).
   - **Exact elimination of $p_{\mathrm{val}}$:** Define $F(c_v, c_k, r) = \mathbb{E}_{g,\xi,y}\big[\|\Pi_{C_T^\circ}(r g + c_k \Xi_{\mathrm{key}} + c_v \Xi_{\mathrm{val}} - e_q)\|_2^2\big]$. Because $v \mapsto \mathrm{dist}^2(v, C_T)$ is convex and $(c_v, c_k, r) \mapsto r g + c_k \Xi_{\mathrm{key}} + c_v \Xi_{\mathrm{val}} - e_q$ is affine, $F$ is jointly convex. Under balanced labels $\mathbb{P}(y = +1) = 1/2$, $F(-c_v, c_k, r) = F(c_v, c_k, r)$, so $F(0, c_k, r) \le F(c_v, c_k, r)$ for every $(c_v, c_k, r)$. Thus $p_{\mathrm{val}}^* = 0$ identically in the proportional limit for all $a_v \ge 0$ (no $1/\sqrt{d}$ heuristic needed). *Generalization:* class imbalance $\pi \ne 1/2$ breaks evenness and induces $c_v^* \ne 0$, shifting $\alpha_c$ even when $a_k = 0$.
   - **Ruling out $p_{\mathrm{key}} \le 0$ above $\alpha_c(0, T)$:** Letting $f(\tau) = \mathbb{E}[\|\Pi_{C_T^\circ}(g - B_\tau)\|_2^2]$ with $B_\tau = -\tau \Xi_{\mathrm{key}}$, Moreau's theorem gives $f'(0) = -2 a_k\,\mathbb{E}\big[\sum_{t \ne q} (\Pi_{C_T^\circ}(g))_t\big] < 0$ for any $a_k > 0$ (since every $w \in C_T^\circ$ has $w_t \ge 0$ for $t \ne q$). By convexity of $f$, $f(\tau) \ge f(0) = \delta(C_T^\circ)$ for all $\tau \le 0$, and $\alpha_c(\rho, T) = 1/\min_{\tau \ge 0} f(\tau) > \alpha_c(0, T)$. Thus for $\alpha > \alpha_c(\rho, T)$, feasibility with $p_{\mathrm{key}} \le 0$ fails with probability $1 - e^{-cd}$.
   - **Candès-Sur compactification for $p_{\mathrm{key}} = 1$:** By scale invariance, feasibility with $p_{\mathrm{key}} > 0$ is equivalent to $p_{\mathrm{key}} = 1$ and $\inf_{\tilde{p} \in \mathbb{R}^{d-2}} \max_{w \in K^\circ \cap B_1} \langle \tilde{G}\tilde{p} + \Xi_{\mathrm{key}}, w \rangle < 0$. Whenever $\alpha > \alpha_c(\rho, T) > \alpha_c(0, T)$, the zero-signal sphere problem has strictly positive minimum $\min_{\|\hat{p}\|_2 = 1} \max_{w \in K^\circ \cap B_1} \langle \tilde{G}\hat{p}, w \rangle \ge c_0 \sqrt{d}$ w.h.p. while $\|\Xi_{\mathrm{key}}\|_2 \le C_\Xi \sqrt{d}$ w.h.p., so any $\|\tilde{p}\|_2 > R_0 := 2 C_\Xi / c_0$ is automatically infeasible. Restricting to the compact convex ball $\|\tilde{p}\|_2 \le R_0$ satisfies the hypotheses of CGMT (Thrampoulidis, Oymak, Hassibi 2015) rigorously; the remaining L3 technical lemma is uniform concentration of $r \mapsto \frac{1}{\sqrt{d}}\|\Pi_{K^\circ}(r g + \Xi_{\mathrm{key}})\|_2$ over $r \in [0, R_0]$.

#### 2. Closed-loop CGMT predictions: max-margin norm, signal alignment, test selection, and soft-margin

1. **Exact 2D convex program for $\alpha < \alpha_c(\rho, T)$.**
   Writing the shifted-cone dual vector per sample as $z_i = B_m \lambda_i \in C_T^\circ$ (where $B_m$ has columns $e_t - e_{q_i}$ for $t \ne q_i$) gives $\mathbf{1}^\top \lambda_i = -(z_i)_{q_i} = \langle -e_{q_i}, z_i \rangle$. Positive homogeneity over $z \in (C_T^\circ)^n$ reduces the CGMT auxiliary minimax for $\min \|p\|_2$ s.t. $(x_{i,q_i} - x_{i,t})^\top p \ge 1$ to the two-variable convex program over $(c_k, r) \in \mathbb{R} \times \mathbb{R}_{\ge 0}$:
   $$\|p_{\mathrm{mm}}\| \xrightarrow{\mathbb{P}} \min_{c_k \in \mathbb{R},\, r \ge 0} \sqrt{c_k^2 + r^2} \quad \text{s.t.} \quad \sqrt{\alpha\,\mathbb{E}\big[\mathrm{dist}^2(r g + c_k \Xi_{\mathrm{key}} - e_q, C_T)\big]} \le r.$$
   Consistency checks: (i) sending the unit margin $1 \to 0$ (or $r \to \infty$ with $\tau = c_k / r$) recovers AMENDMENT 11's $\alpha_c(\rho, T)$; (ii) at $T = 2, \rho = 0, \alpha \ll 1$, $r^* \approx \sqrt{\alpha/2}$, matching the exact $n=1$ norm $\|x_1 - x_2\|^{-1} \approx 1/\sqrt{2d}$. From $(c_k^*, r^*)$ this predicts, with zero free parameters:
   - max-margin norm $\|p_{\mathrm{mm}}\| = \sqrt{(c_k^*)^2 + (r^*)^2}$ and margin $\gamma_{\mathrm{mm}} = 1/\|p_{\mathrm{mm}}\|$,
   - ground-truth key alignment $\cos(p_{\mathrm{mm}}, e_{\mathrm{key}}) = c_k^* / \|p_{\mathrm{mm}}\|$,
   - fresh-data selection of $p_{\mathrm{mm}}$, $F_{\mathrm{test}}(p_{\mathrm{mm}}) = \mathbb{P}\big(Z_q + \rho \cos(p_{\mathrm{mm}}, e_{\mathrm{key}}) > \max_{t \ne q} Z_t\big)$ for iid $Z_t \sim \mathcal{N}(0,1)$.
   - **Pre-registered check C1 (exploratory):** Across a grid of $(\alpha, \rho, T)$ with $\alpha < \alpha_c(\rho, T)$ at $d = 400$ (fresh seeds 2000..2029), empirical medians of $\|p_{\mathrm{mm}}\|$, $\cos(p_{\mathrm{mm}}, e_{\mathrm{key}})$, and $F_{\mathrm{test}}(p_{\mathrm{mm}})$ match the 2D CGMT prediction within 5% relative error (or 0.03 absolute for cosine and selection). Kill: systematic bias $> 10\%$ at $d = 400$ invalidates the scalar reduction.

2. **Soft-margin Att-SVM CGMT for $\alpha > \alpha_c(\rho, T)$ (explaining soft selection in UNDER).**
   For the convex soft-margin problem $\min_{p,\xi \ge 0} \frac{1}{2}\|p\|_2^2 + \frac{\tilde{C}}{d}\sum_{i=1}^n \xi_i$ s.t. $(x_{i,q_i} - x_{i,t})^\top p \ge 1 - \xi_i$, dual multipliers cap each sample dual vector to the compact set $C^\circ_{\le \tilde{C}/d} = \{z \in C_T^\circ : -z_q \le \tilde{C}/d\}$. Rescaling $\tilde{z}_i = d\, z_i \in C^\circ_{\le \tilde{C}}$ yields a finite CGMT scalar problem over $(c_k, r, \beta)$ valid on both sides of $\alpha_c(\rho, T)$, reducing to hard-margin Att-SVM as $\tilde{C} \to \infty$ and giving finite $\|p_{\mathrm{soft}}\|$ and $\cos(p_{\mathrm{soft}}, e_{\mathrm{key}})$ when $\alpha > \alpha_c(\rho, T)$. Caveat recorded explicitly: CGMT applies to this convex soft-margin QP, not directly to the non-convex `softmax`-inside-`softplus` ERM of `src/attnmargin/model.py`, where replica/AMP analysis (Duranthon et al. `arXiv:2509.21936`) is the natural tool.

3. **Further phase-diagram generalizations (roadmap, not yet derived):**
   - Per-sample Gaussian queries $z_i$ with full $W \in \mathbb{R}^{d \times d}$ ($n / d^2$ scaling above $n > d$, and rank-$r$ $(K, Q)$ nuclear-norm SVM interpolating between $r = 1$ and $r = d$).
   - Top-$k$ token selection ($k$-vs-$(T-k)$ bipartite preference cone replacing the star cone $C_T$).
   - Correlated/anisotropic tokens ($\Sigma \ne I_d$) and elliptical heavy-tailed tokens ($x_{it} = \sqrt{u_{it}} g_{it}$).

#### 3. Amendments to Stage 1 diagnostics, `JEPA_SVM.md`, Stage 2D, and Stage 3 scope

1. **Stage 1 T3 follow-up (locally-optimal Att-SVM in OVER at low $\rho$).**
   In RESULTS 1, OVER-test at $\rho \in \{0.1, 0.25\}$ had `plant_feasible = 0/20` and `score_feasible = 0/20`, yet GD diverged in norm and reached $M \approx 1.00$ (`0.999993` at $\rho = 0.25$). Reason: roughly $T/2 = 12$ noise tokens per sequence have $y_i v^\top x_{it} > 0$, so GD can converge to a **locally-optimal** token selection $\mathrm{opt}^{\mathrm{GD}}_i = \arg\max_t x_{it}^\top p_{\mathrm{GD}}$ (Tarzanagh et al. `2306.13596` Section 2.2) without separating `opt^score`. **Pre-registered check C2 (exploratory, on existing `results/test_over_b4_rho*.json` or deterministic replay of the same seeds):** check feasibility of $\mathrm{SVM}(\mathrm{opt}^{\mathrm{GD}})$ and report $\cos(p_{\mathrm{GD}}, p_{\mathrm{mm}}(\mathrm{opt}^{\mathrm{GD}}))$ at $\rho \in \{0.1, 0.25, 0.5, 1, 2\}$. Prediction: $\mathrm{SVM}(\mathrm{opt}^{\mathrm{GD}})$ is feasible in $\ge 18/20$ seeds and median cosine exceeds 0.80 at B4. Kill: if feasible in $< 10/20$ seeds, low-$\rho$ OVER sparsification is not governed by a feasible local Att-SVM.

2. **`JEPA_SVM` Fisher-preconditioning checks (strengthening AMENDMENT 7 and `docs/JEPA_SVM.md`).**
   Note the exact identity $\nabla L(p) = \Sigma_p \nabla D(p) = \nabla^2 D(p) \nabla D(p)$, where $\Sigma_p = \mathrm{Cov}_{s(p)}(x, x)$ is the exponential-family Fisher matrix. Three additions to K-a..K-d before any JEPA run:
   - In K-b (interior target, $n = 1$), test both $p(0) = 0$ and saturated off-center starts near a wrong vertex; prediction: $\Sigma_p \succ 0$ on $\mathrm{aff}\{x_t\}$ guarantees no finite local minima, but near-zero $\Sigma_p$ causes numerical stalling of GD on $L$ while Newton/GD on $D$ still converges.
   - In K-c (vertex target), test both $n = 1$ (including obtuse/unequal-length support tokens where negative cross terms shift finite margins by $\ln(\|x_t - x_o\|/\|x_u - x_o\|)$) and $n > 1$ multi-sample instances to check whether $L(p)$ gets trapped on wrong tokens when $D(p)$ reaches `Att-SVM`.
   - Literature anchors added to `JEPA_SVM.md` before any claim: Thrampoulidis (`arXiv:2402.18551`, NeurIPS 2024) for the exact face-SVM + finite in-support log-odds decomposition in next-token prediction, Rubacher (ICML) for exponential-family Fisher geometry of softmax attention, and Duranthon et al. (`arXiv:2509.21936`, ICLR) for single-location softmax regression asymptotics. Future extension: replace fixed $m(p) = \sum_t s_t x_t$ (trapped in $\mathrm{conv}\{x_t\}$) with a learned value projection $W_V$ and cosine loss.

3. **Stage 2B explanation and correction to Stage 2D's selectability gate (fixing AMENDMENT 5).**
   - **Stage 2B R2 mechanism:** In `results/stage2b_test.json`, real and permuted-label returns share nearly identical feasibility above the Gaussian null at $n_b = 3, 4, 6$ (`0.245` vs `0.240` vs `0.1525` at $n_b = 4$). Because `opt = argmax_t (y_i r_t)` picks the extreme-return day in the 20-day window and unsigned volatility/volume features (`log(H/L)`, `volume z-score`) correlate with large $|r_t|$ for *both* $y_i = +1$ and $y_i = -1$, a direction $p$ loading on range/volume separates `opt` regardless of label sign.
   - **Defect in AMENDMENT 5's per-window gate:** Solving Att-SVM feasibility on a single window ($n_b = 1$) is vacuous: when `opt = argmax_t y_i v^T x_{it}`, $p = y_i v$ separates `opt` on $100\%$ of single windows (confirmed at $n_b = 1$ in Stage 2B: `1.00/1.00/1.00`), and when $d \ge T - 1$ (Stage 2A `all-MiniLM-L6-v2`, $d = 384, T \le 64$), affinely independent tokens are $100\%$ feasible for *any* `opt`. Therefore, AMENDMENT 5's Stage 2D gate is amended before any Stage 2A/2D run: replace the per-window binary feasibility flag with **normalized single-window margin width** $(\|p_{\mathrm{mm}}\| \cdot \overline{\|x\|})^{-1}$ or **batch/soft-margin separability** across a local neighborhood of windows.

4. **Stage 3 prioritization (deprioritising quantum side studies).**
   Q3 (tensor spectrum) is already closed in AMENDMENT 10a. Q1 (Grover perceptron query counts) and the $\le 12$-qubit VQC simulator of AMENDMENT 5 are **deprioritised / parked** unless explicitly requested with a classical sublinear baseline (e.g. Clarkson, Hazan, & Woodruff 2012, $\tilde{O}((n+d)/\epsilon^2)$ multiplicative-weights SVM, and LSH/MIPS violator search). Priority order for remaining Stage 3 work is: (1) complete F3 and C1/C2 + L3 proof writeup, (2) soft-margin CGMT, (3) `JEPA_SVM` tests K-a..K-d, (4) Stage 2A/2D with the corrected margin gate, and (5) Q2 classical structured solvers (active-set, Toeplitz/FFT lagged windows, JL margin-preserving projections tied to CGMT $\gamma_{\mathrm{mm}}$).

Changes none of T1-T6, F1-F3, G1, or RESULTS 1-4. No code has been written and no new experiment has been run under this amendment.

### AMENDMENT 13a (2026-12-15, reconciling AMENDMENT 13 with RESULTS 5 and adding finite-d check C1b)

**Clarification on order.** `RESULTS 5` (the final four F3 cells completing `results/phase_score_f3.json`) landed concurrently with `AMENDMENT 13`; all 8 F3 cells pass `F3a` within 1.2% (`F3b` passes on `T = 4, 8`). Two notes and one finite-size check are added before any `C1`/`C2` code is written:

1. **Finite-$d$ explanation for the `-0.5%` bias in `RESULTS 5` (check C1b).** Across the 8 `RESULTS 5` cells at $d = 400$, the mean relative error is `-0.55%` (7 of 8 below the $d \to \infty$ prediction). Because `make_planted` separates out both `KEY_AXIS` and `VALUE_AXIS` ($p_{\mathrm{val}}^* = 0$ by Section 1.3 of `AMENDMENT 13`), the residual Gaussian noise matrix $\tilde{G}$ has $d - 2 = 398$ columns while $\alpha = n/d$ uses $d = 400$, predicting an exact finite-$d$ offset of $(d - 2)/d - 1 = -2/400 = -0.50\%$. **Check C1b (exploratory):** test $a_v = 0$ vs. $a_v = \rho$ at $d = 400$ (predicted finite-$d$ offset shifts from `-2/d = -0.50%` to `-1/d = -0.25%`) and verify shrinkage at $d = 800$.
2. **`F3b_increasing_in_rho` JSON quirk.** In `results/phase_score_f3.json`, `F3b_increasing_in_rho` prints `false` for `T = 6` and `T = 12` only because `scripts/12_score_f3.py` requires `len(r) >= 2` and those two held-out $T$ values have one $\rho$ each (`RESULTS 5` correctly scores `F3b` on `T = 4, 8`).
3. **Full derivations.** Line-by-line derivations for `AMENDMENT 13` and `13a` are recorded in `docs/THEORY_NOTES.md`; expanded literature links and Fisher-preconditioning details are recorded in `docs/PRIOR_ART.md` and `docs/JEPA_SVM.md`.

Changes none of T1-T6, F1-F3, G1, or RESULTS 1-5. No code has been written and no new experiment has been run under this amendment.

### NOTE (2026-12-15): independent check of AMENDMENT 13 and `docs/THEORY_NOTES.md`
Sections 1 to 5 of the theory notes were checked line by line, and two numerical checks were run (section 6 of the notes; `results/theory_check/`). Result: the algebra and the zero-signal argument hold, the 2D CGMT program matches exact SVM solves on four spot cells, and the large-$T$ scaling holds numerically. Corrections that stand over the wording above: the $\rho > 0$ result is a proof outline, not an L3 theorem (the heading "Rigorous L3 upgrade" overstates it); the $-2/d$ explanation of the F3 bias is consistent with the data but unconfirmed until C1b is run; the Stage 1 and Stage 2B mechanisms in item 3 are untested heuristics. No prediction, tolerance or kill rule in AMENDMENT 13 was changed.

### AMENDMENT 13b (2026-12-15, L3 proofs completed in `docs/THEORY_NOTES.md` Section 7)
To vindicate the L3 wording flagged in the `NOTE (2026-12-15)` above, the three missing proof gaps in `docs/THEORY_NOTES.md` were completed in full:
1. **Section 1.2 (large-$T$ isotonic scaling):** Replaced the $O_P(1)$ sketch with a two-sided upper + Mill's-ratio/Chernoff lower bound proving $\delta(C_T^\circ) = 2\ln T - 3\ln(2\ln T) + O(1)$.
2. **Section 2.3 (Theorem 2, $\rho > 0$ feasibility boundary):** Replaced the outline with a complete non-asymptotic high-probability proof for $\alpha \le \alpha_c(\rho, T) - \epsilon$ (via $\mathcal{W}_1$, CGMT Theorem 3(ii), and Bernstein concentration on $Z_i^2$) and $\alpha \ge \alpha_c(\rho, T) + \epsilon$ (via $S^{d-3}$ sphere normalization, $S^1$ net compactification, constant-size 2D net, and Gordon's 1985 sphere inequality), eliminating the uniform-convergence gap.
3. **Section 3.2 (Theorem 3, 2D norm/alignment/selection limits):** Added a complete proof for $\alpha \le \alpha_c(\rho, T) - \epsilon$ via bounded margin-1 norm ($M_1$), CGMT interior upper bound, and 3D net + Gordon's sphere lower bound on $K_\eta'$ ($r \ge \eta_0$).
4. **What remains unproved / heuristic:** These proofs apply strictly to i.i.d. Gaussian tokens with a fixed query and await independent review. The `-2/d` explanation of `RESULTS 5` (`C1b`), Stage 1 OVER local-SVM (`C2`), Stage 2B volatility/volume mechanism, soft-margin CGMT vs. non-convex softmax ERM, and `JEPA_SVM` `K-a..K-d` remain empirical/unproved hypotheses.

Changes none of T1-T6, F1-F3, G1, or RESULTS 1-5. No code has been written and no new experiment has been run under this amendment.

### AMENDMENT 14 (2026-12-15, Soft-margin Theorem 4, Test-accuracy Corollary 3.3/4.1, Stage 1 coupling C2+C3, JEPA_SVM K-d/J4/J5, Stage 2B R2b, upgraded Stage 2D gate, and Stage 3 priorities)

**Disclosure:** No code has been written and no new experiment has been run under this amendment. All prior scored results (`RESULTS 1..5`, `CLAIMS.csv`, `T1..T6`, `F1..F3`, `G1`, `R1..R4`) are unchanged. Numerical checks `C1`, `C1b`, `C2`, `C3`, `R2b`, `K-a..K-d`, and `J4/J5` remain pre-registered and unrun.

#### 1. CGMT to Test Accuracy (`Corollary 3.3`) and Soft-Margin Att-SVM (`Theorem 4`, `Corollary 4.1`, and Check `C3`)

1. **Test accuracy limit (`Corollary 3.3`, proved in `docs/THEORY_NOTES.md` Section 3.3; not yet independently audited):** For any data-dependent estimator $p^{(d)}$ independent of $X_{\mathrm{test}}$ satisfying $(p^{(d)}_{\mathrm{val}}, p^{(d)}_{\mathrm{key}}, \|\tilde{p}^{(d)}\|_2) \xrightarrow{\mathbb{P}} (0, c_k^*, r^*)$ with $M^* = \sqrt{(c_k^*)^2 + (r^*)^2} > 0$ (including `Theorem 3` $p_{\mathrm{mm}}$ for $\alpha \le \alpha_c - \epsilon$ and non-degenerate `Theorem 4` $p_{\mathrm{soft}}$), any fixed inverse temperature $\beta_{\mathrm{temp}} \in (0, \infty)$ satisfies
   $$\mathrm{Acc}_{\mathrm{test}}(\beta_{\mathrm{temp}} p^{(d)}) \longrightarrow \mathbb{E}_{Z \sim \mathcal{N}(0, I_T)}\!\left[\Phi\!\left(\frac{a_v\, s_1(\beta_{\mathrm{temp}} u^*)}{\|s(\beta_{\mathrm{temp}} u^*)\|_2}\right)\right], \qquad u^*_t = M^*(Z_t + a_k\cos\theta^*\, \mathbf{1}_{t=1}),$$
   and hard-argmax readout gives $\mathrm{Acc}_{\mathrm{hard}}(p^{(d)}) \to \frac{1}{2} + (\Phi(a_v) - \frac{1}{2}) F^*_{\mathrm{test}}$. In `C1` ($d = 400$, fresh seeds `2000..2029`), add the prediction that empirical $\mathrm{Acc}_{\mathrm{test}}(\beta_{\mathrm{temp}} p_{\mathrm{mm}})$ at $\beta_{\mathrm{temp}} \in \{1, 4, \infty\}$ matches Corollary 3.3 within `0.02` absolute accuracy.
2. **Soft-margin Att-SVM CGMT for all $\alpha > 0$ (`Theorem 4` and `Corollary 4.1`, proved in `docs/THEORY_NOTES.md` Section 4; not yet independently audited):** For $\min_{p,\xi \ge 0} \frac{1}{2}\|p\|_2^2 + \frac{\tilde{C}}{d}\sum_{i=1}^n \xi_i$ s.t. $(x_{i,1} - x_{i,t})^\top p \ge 1 - \xi_i$ ($\tilde{C} > 0$), $(p_{\mathrm{soft},\mathrm{val}}, p_{\mathrm{soft},\mathrm{key}}, \|\tilde{p}_{\mathrm{soft}}\|_2) \to (0, c_k^{\mathrm{soft}}, r^{\mathrm{soft}})$ with probability $1 - C e^{-cd}$ for all $\alpha > 0, \rho \ge 0, a_v \ge 0, T \ge 2$. When $\rho > \mathbb{E}[\max_{t=2}^T Z_t]$ ($Z_t \stackrel{\text{iid}}{\sim} \mathcal{N}(0, 1)$, including every $\rho > 0$ at $T=2$), $M_{\mathrm{soft}}^* > 0$ everywhere and Corollary 3.3 yields exact $\cos(p_{\mathrm{soft}}, e_{\mathrm{key}})$, $F_{\mathrm{test}}(p_{\mathrm{soft}})$, and $\mathrm{Acc}_{\mathrm{test}}(\beta_{\mathrm{temp}} p_{\mathrm{soft}})$; when $\rho < \mathbb{E}[\max_{t=2}^T Z_t]$ and $\alpha$ is sufficiently large, the $(T-1)$-way hinge tie at $p=0$ forces exact collapse $p_{\mathrm{soft}} = 0$ w.h.p.
3. **Pre-registered check `C3` (exploratory, testing `Theorem 4` and comparing against `UNDER` softmax ERM):**
   - *Part C3a (Proportional-$d$ check of `Theorem 4` + `Corollary 4.1`):* At $d = 200$, $T = 8$, $\alpha = 2.0 > \alpha_c(\rho, T)$ across $\rho \in \{0.5, 1.0, 2.0, 4.0\}$ and $\tilde{C} \in \{0.5, 2.0, 8.0\}$ (20 fresh seeds `3000..3019`), check empirical medians of $\|p_{\mathrm{soft}}\|_2$, $\cos(p_{\mathrm{soft}}, e_{\mathrm{key}})$, $F_{\mathrm{test}}(p_{\mathrm{soft}})$, and $\mathrm{Acc}_{\mathrm{test}}(p_{\mathrm{soft}})$ (plus the $p_{\mathrm{soft}} = 0$ collapse at low $\rho$ / large $\alpha$). *Kill C3a:* systematic bias $> 10\%$ on nonzero $\|p_{\mathrm{soft}}\|_2$ or $> 0.05$ on cosine / selection / accuracy at $d = 200$ refutes Theorem 4's asymptotics.
   - *Part C3b (Scoped empirical comparison with non-convex `UNDER` GD ERM):* On `UNDER-test` (`n = 512, T = 32, d = 8`, `results/test_under_b4_rho*.json` or deterministic replay of seeds `1000..1019`, $\eta = 8.0$, focusing on infeasible $\rho \in \{0.5, 1.0, 2.0, 4.0\}$ where `RESULTS 2` found finite minimizers), solve Theorem 4's soft-margin Att-SVM across $\tilde{C} \in \{0.5, 2.0, 8.0, 32.0\}$ and report $\cos(p_{\mathrm{ERM}}, p_{\mathrm{soft}})$, norm ratio $\|p_{\mathrm{ERM}}\|/\|p_{\mathrm{soft}}\|$, and differences in $M, F_{\mathrm{test}}, \mathrm{Acc}_{\mathrm{test}}$ (explicitly keeping Theorem 4 scoped to the convex QP and leaving smooth `softplus` ERM non-asymptotics outside the theorem unless separately analyzed via replica/AMP per `arXiv:2509.21936`).

#### 2. Stage 1 coupling: `C2` (`OVER` local Att-SVM + Vasudeva rate) paired with `C3` (`UNDER`)

In `OVER-test` (`n = 48, T = 24, d = 96`, `results/test_over_b4_rho*.json` or deterministic replay of seeds `1000..1019` across $\rho \in \{0.1, 0.25, 0.5, 1, 2\}$), pair `AMENDMENT 13`'s `C2` local-SVM feasibility check ($\mathrm{SVM}(\mathrm{opt}^{\mathrm{GD}})$) with Stage 1's descriptive rate test `D1`: fit $1 - \cos(p_{\mathrm{GD}}(t), p_{\mathrm{mm}}(\mathrm{opt}^{\mathrm{GD}})) \approx a / \log t$ vs. $a / t^{0.5}$ across snapshots $t \in [10^3, 10^6]$ and track $\|p_{\mathrm{GD}}(t)\|_2 / \log t$. Paired with `C3` in `UNDER-test`, this tests whether Stage 1 training behavior is explained by local hard-margin max-margin geometry in `OVER` ($\alpha < \alpha_c$) vs. regularized/soft-selection minimizers in `UNDER` ($\alpha > \alpha_c$).

#### 3. Strengthening `JEPA_SVM` (`docs/JEPA_SVM.md`): operational `K-d` + `J4` and `J5`

1. **`K-d` operationalized:** For any face target $y \in \mathrm{conv}\{x_1, \dots, x_T\}$, identify $F(y)$ via the minimal-face LP support $\{a : \max\{\mu_a : \mu \in \Delta^{T-1}, \sum_t \mu_t x_t = y\} > 0\}$, solve the equality+margin face-SVM QP ($p_F$, direction $\hat{p}_F = p_F / \|p_F\|_2$), and compute the orthogonal min-norm in-face max-entropy parameter $p_{\mathrm{ent}} \in \mathrm{span}\{x_a - \bar{x}_F : a \in F(y)\}$. Pre-registered pass thresholds for both $D(p)$ and $L(p)$ on symmetric `(1/2, 1/2)` and asymmetric `(1/3, 2/3)` face targets: $\cos(p_{\mathrm{GD}}, \hat{p}_F) \ge 0.95$ and in-face normalized weight $\ell_1$ error $\|s_F / \sum_{a \in F} s_a - s^{(F)}(p_{\mathrm{ent}})\|_1 \le 0.02$.
2. **`J4` (Multi-sample planted JEPA regression across $\rho, \alpha$; exploratory, outside Gaussian theorem):** Run GD on $L(p) = \frac{1}{n}\sum_i \|m_i(p) - y_i\|^2$ (from $p = 0$ and saturated off-center starts near a wrong token) and on convex dual $D(p) = \frac{1}{n}\sum_i (\log\sum_t e^{x_{it}^\top p} - y_i^\top p)$ on OVER (`n=48, T=24, d=96`) and UNDER (`n=512, T=32, d=8`) at $\rho \in \{0.25, 1, 2, 4, 8\}$ (20 fresh seeds `4000..4019`), for noiseless ($y_i = x_{i,q_i}$) and noisy ($y_i = x_{i,q_i} + \sigma_y \epsilon_i, \sigma_y \in \{0.5, 1.0\}$) targets. Report $M$, $F_{\mathrm{test}}$, target MSE, $\cos(p, p_{\mathrm{AttSVM}})$ (when $\sigma_y = 0$ and feasible), and Fisher-stalling ($\nabla L = \Sigma_p \nabla D$) differences. *Kill `J4`:* if $L$ and $D$ remain within `0.03` on $F_{\mathrm{test}}$ and `0.05` on $M$ across all tested $(\rho, \alpha)$ and starts, Fisher wrong-vertex trapping is not practically significant in planted regression.
3. **`J5` (Escaping $\mathrm{conv}\{x_t\}$: cosine loss and learned $W_V$; exploratory):** In the noisy planted JEPA setup ($T \le d, \sigma_y = 1.0$), test cosine loss $1 - \langle m(p), y \rangle / (\|m(p)\|_2 \|y\|_2)$ and learned value projection $m_{W_V}(p) = W_V \sum_t s_t(p) x_t$ (initialized at $W_V = I_d$, equal tuning budget) against raw $L(p)$. *Kill `J5`:* if neither extension outperforms raw $L(p)$ on held-out target cosine/MSE or $F_{\mathrm{test}}$ by more than the 95% bootstrap CI, keep Stage 3 JEPA-lite restricted to fixed $m(p) = \sum_t s_t x_t$.

#### 4. Stage 2B mechanism ablation (`R2b`) and concrete Stage 2D gate specification

1. **Pre-registered ablation `R2b` (exploratory, on `data/prices/` 20 test tickers of `results/stage2b_test.json`, $n_b \in \{1, 2, 3, 4, 6\}$):** Test the unsigned range/volume mechanism of `docs/THEORY_NOTES.md` Section 5 by comparing `score_argmax` Att-SVM feasibility across four conditions: (a) full 5 standardized features from `src/attnmargin/returns.py` (`r`, `log(h/lo)`, `log(c/o)`, `gap`, `z`), (b) signed-only features (`{r}` alone, and `{r, log(c/o), gap}` removing unsigned `log(h/lo)` and `z`), (c) marginal rank-Gaussianization preserving linear correlations vs. within-window shuffling of `(log(h/lo), z)` breaking $|r_t|$-variance coupling, and (d) matched-covariance $\mathcal{N}(0, \hat{\Sigma})$ Gaussian null.
   - *Prediction:* removing or within-window shuffling `(log(h/lo), z)` reduces the real-minus-Gaussian excess feasibility at $n_b \in \{3, 4, 6\}$ (`0.092` at $n_b = 4$) to $\le 0.02$ (inside the i.i.d. Gaussian 99% CI).
   - *Kill `R2b`:* if return-only `{r}` or matched-covariance Gaussian retains $> 75\%$ of the excess feasibility at $n_b = 4$, the Stage 2B excess is driven by marginal return heavy tails or linear feature covariance rather than specifically unsigned range/volume coupling.
2. **Concrete upgrade of Stage 2D's gate (`AMENDMENT 5`, before any Stage 2A or 2D run):**
   - *Oracle diagnostic metric:* single-window **normalized margin width** $\hat{\gamma}_{\mathrm{norm}}^{(i)} := (\|p_{\mathrm{mm}}^{(i)}\|_2\, \overline{\|x_i\|_2})^{-1}$ with $\overline{\|x_i\|_2} := \frac{1}{T}\sum_{t=1}^T \|x_{i,t}\|_2$ for $\mathrm{opt}_i = \arg\max_t y_i v^\top x_{it}$. Because $\mathrm{opt}_i$ depends on the test label $y_i$, $\hat{\gamma}_{\mathrm{norm}}^{(i)}$ is strictly an offline **oracle diagnostic** (evaluating P2: whether true token margin predicts windows where attention outperforms MLP) and is forbidden at inference.
   - *Deployable test-time gate (no label leak):* for the gated test arm in P3, compute selectability without $y_i$ using the train-fitted direction $p_{\mathrm{train}}$'s normalized top-two logit margin on $x_i$ (threshold tuned strictly on dev) or local dev-neighborhood batch margin.
   - *Mandatory orthogonal-to-head diagnostic ($p \perp v$):* alongside unconstrained $p_{\mathrm{mm}}^{(i)}$, solve the head-orthogonal Att-SVM constrained to $p^\top v = 0$ and report both $p \perp v$ feasibility and normalized orthogonal margin width $\hat{\gamma}_{\mathrm{norm},\perp}^{(i)}$. This rules out the trivial $p = y_i v$ solution (which gave `1.00` single-window feasibility at $n_b = 1$ in `RESULTS 4`) and quantifies value-vs-key subspace separation on real tokens.
   - *High-dimensional fallback ($d \ge T - 1$, Stage 2A `all-MiniLM-L6-v2` with $d = 384, T \le 64$):* add a local-neighborhood batch gate ($n_b > d/(T-1)$ windows solved by `Theorem 4` soft-margin Att-SVM with dev-tuned $\tilde{C}$) so feasibility is not trivially `1.00` by token affine independence.

#### 5. Synced Stage 3 priority order (`docs/ROADMAP.md`)

`docs/ROADMAP.md` is synced to 2026-12-15 status: `G1`, `OVER-test`, `UNDER-test` (+ `AMENDMENT 8`), `Stage 1c F1-F3`, `Stage 2B`, `make reproduce` (`965 s`, charts updated), and `Theory L3 Theorems 1-4` written (`Theorems 1-3` second-checked; `Section 3.3` & `Theorem 4` awaiting independent audit). Remaining execution order: `(1)` `C1`, `C1b`, `C2`, `C3` numerical checks; `(2)` `JEPA_SVM` `K-a..K-d` then `J4`, `J5`; `(3)` Stage 2B `R2b` ablation then Stage 2A / Stage 2D with the upgraded margin + $p \perp v$ + label-free gate; `(4)` `Q2` classical structured solvers (constraint generation, Toeplitz/FFT lagged windows, JL projections) & primal/dual crossover; `(5)` external audit and `STOP-2` blind check. Quantum `Q1` and the $\le 12$-qubit VQC simulator remain **parked**.

Changes none of T1-T6, F1-F3, G1, R1-R4, or RESULTS 1-5. No code has been written and no new experiment has been run under this amendment.

### AUDIT 1 ERRATA (2026-12-15, after the blind audit in `docs/AUDIT_1.md`; original text above is left unchanged)
A fresh agent audited the code, `results/` and this file. Corrections and relabellings that stand over earlier wording:
1. **RESULTS 2, fresh-data selection (audit M3).** The sentence "fresh-data selection $F_{\text{test}}$ is at chance (0.03 to 0.04 against $1/T = 0.031$)" holds for $\rho \le 0.5$ only. At $\rho = 1$ the median is 0.155 (99.17% CI [0.137, 0.162]), about five times chance. Train mass $M$ rises smoothly with $\rho$ (0.283, 0.272, 0.301, 0.365, 0.751, 0.983 for $\rho$ = 0.1 to 4), so the UNDER result is a smooth rise, not a threshold, and $H_A$'s clause about the learned direction matching the Att-SVM cannot be evaluated where the SVM is infeasible.
2. **T4 (audit M2).** The recorded "pass" is mechanical. The grid jumps from 0 to 1 feasibility between $\rho = 4$ and $\rho = 8$, so the log-interpolated $\rho_{50} = 5.657$ is the same for any true threshold in $(4, 8]$ and the pre-registered window [4.1, 9.3] cannot fail inside the bracket. T4 is relabelled: threshold in $(4, 8]$, prediction not discriminated. F3c ("met by RESULTS 2") rests on the same artefact and is withdrawn; F3c is unmet and untested. A finer grid ($\rho$ = 5, 6, 7) at UNDER-test would test it and has not been run.
3. **AMENDMENT 3 item 1 (audit m4).** The UNDER values of $\alpha_T = n(T-1)/d$ are 480 (UNDER-dev) and 1984 (UNDER-test), not 240 and 496. The conclusion that neither regime is "generically feasible" is unchanged.
4. **Tolerances and the $-2/d$ explanation are post-hoc (audit M4).** The 4% tolerance (AMENDMENT 9) and the 5% tolerance (AMENDMENT 11) were fixed after dev results were seen, and are 4 to 10 times looser than the observed errors; decisions use point estimates, not the Bonferroni intervals. The $-2/d$ account of the F3 bias (AMENDMENT 13a) was offered after the bias was seen; the zero-signal data do not follow a $1/d$ law (mean error -0.20% at $d = 400$, -0.56% at $d = 800$), so it is not supported as stated. 15 of 18 crossing estimates lie below the prediction and the cause (prediction Monte Carlo error, interpolation estimator, or a real offset) is unresolved.
5. **Stage 2B (audit M5, m1).** Arm A1 (fixed head) has no intercept and cannot represent the 52.7% base rate, so its deficit against the majority baseline and against B1 to B3 is partly structural. "Equal tuning" is by configuration count only, B3 has no early stopping, validation differences between grid cells are of order $10^{-5}$ to $10^{-4}$, and there is one training seed per arm. R1 and R4 pass because every arm sits at or below the constant predictor, so they have little power against a small edge. R2 is borderline: the two-proportion $z$ statistics at $n_b$ = 3, 4, 6 are 2.07, 3.3 and 2.26, and the Gaussian value lies outside the real arm's 99% Wilson interval at all three, not only at $n_b = 4$; the $n_b = 1$ check is vacuous.
6. **Provenance (audit M1).** Most raw inputs of the scored files carry `dirty = true` (OVER 6 of 7, UNDER 9 of 9, phase $d$ = 400 4 of 6, F3 4 of 8), because untracked result files were in the tree; the scoring files' own manifests say `dirty = false`. `verify_claims.py --strict` checks only the cited file's manifest. Library versions (scipy, HiGHS) are not recorded. `make reproduce` does not rerun the $10^6$-step sweeps.
7. **AMENDMENT 13 NOTE (audit m8).** The 2D CGMT program matched exact SVM solves on three of four spot cells (norm within 2.2%); at $T = 8$, $\rho = 1$, $\alpha = 0.3$ the program norm is 9.6% below the solves (about two standard errors), which exceeds the 5% criterion of check C1 and is open until C1 is run at larger $d$.
No prediction, tolerance or kill rule is changed by this entry. Open items and proposed follow-ups are listed in `docs/AUDIT_1.md`.

### AMENDMENT 15 (DRAFT, 2026-12-15): Stage 2B version 2, a fair re-test on fresh data
**Status: DRAFT. Not in force until the user approves it; once approved it is committed before any new data are fetched or any code is written for it. No code has been written and no new data have been read under this draft.** It answers audit findings M5 and m1 (`docs/AUDIT_1.md`) and changes nothing in RESULTS 4, which stays as the version-1 record.

**Disclosure.** I have seen the version-1 test results (all five arms at or below the majority baseline on 20 test tickers, 2019 to 2024). Because stock moves are strongly correlated across tickers, new tickers over the same dates would not be independent evidence, so the confirmatory data below are in a new time period. Priors written here are therefore not blind to version 1: I expect the version-1 conclusion (no detectable edge) to survive.

**1. What was unfair in version 1 (audit M5).** (a) Arm A1 has no intercept and cannot represent the 52.7% up-day rate; A2 and B1 to B3 have one. (b) "Equal tuning" meant six configurations per arm, but A1 trained for 3000 GD steps and the others for a fixed 15 epochs with no early stopping. (c) Validation log loss differed between grid cells by about $10^{-5}$ to $10^{-4}$, so the chosen configuration was close to noise. (d) One training seed per arm; the bootstrap ignored training randomness. (e) Accuracy against majority has little power when every model is near the constant predictor.

**2. Arms (all fitted with logistic loss on the same standardised tokens).**
- A1-theory: the existing fixed-head, fixed-direction attention (no intercept). Kept so that version 1 is comparable.
- A1b: the same plus one learned scalar intercept (full-batch GD, intercept initialised at 0).
- A2, B1, B2, B3: as in version 1 (each with its own learned bias).
- C0: the constant predictor, logit = log-odds of the training up-day fraction. It is the reference for every comparison.

**3. Equal tuning, fixed now.** Every arm gets exactly 18 configurations, scored by mean validation log loss over 3 training seeds (A1-theory and A1b are deterministic, so one fit). Adam arms: learning rate $\{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$, weight decay $\{0, 10^{-3}\}$, maximum epochs $\{5, 15, 40\}$, with the epoch of best validation log loss kept within each fit (early stopping, patience 5). GD arms: learning rate $\{0.5, 2, 8\}$, ridge $\{0, 10^{-2}\}$, steps $\{300, 1000, 3000\}$. Ties within $10^{-4}$ in mean validation log loss are broken toward the smaller learning rate, then the smaller step budget. Dev data: the 20 version-1 dev tickers, train 2010-01-01 to 2015-12-31, validate 2016-01-01 to 2018-12-31. No test-period or fresh-ticker data are used for tuning.

**4. Positive control, run on dev data before any confirmatory data are fetched.** Keep the real dev windows and replace the labels by $y = \mathrm{sign}(\kappa\, z + \varepsilon)$ where $z$ is the standardised return of the last token, $\varepsilon \sim \mathcal{N}(0, 1)$, and $\kappa = 0.126$, which gives a Bayes accuracy of 0.54. Repeat with 20 label draws. Each arm is scored by whether its validation log loss is below C0's with the same month-block bootstrap used below. An arm detects the planted edge in at least 16 of 20 draws, or it is marked "underpowered" and its null result on real data is not interpreted. This tells the reader what size of edge the design could have seen.

**5. Confirmatory data.**
- Tickers (40): the 20 version-1 test tickers (AMZN GOOGL V MA UNH CVX BAC WFC DIS NKE ABT TMO COST CMCSA ADBE TXN QCOM LOW MDT HON) and 20 new tickers named now, before their returns are read: AMGN BA BMY CAT DE GILD GS LMT MMM MO NEE NVDA SBUX TGT UNP UPS USB MS AXP CVS.
- Training window: 2010-01-01 to 2018-12-31, no refit (as version 1; the models are stale by design). Configurations come from section 3.
- **Primary test window: 2025-01-01 to the last complete trading day on the fetch date, which is recorded in the manifest.** I have not read any 2025 or later returns. Secondary (exploratory, labelled so): the new 20 tickers over 2019-01-01 to 2024-12-30, and the old 20 over 2025 onward alone.
- Fetch: Yahoo through `yfinance`, same as version 1; the new fetch downloads data from an external service and needs the user's yes first. Checksums go in the manifest, since Yahoo can revise history.

**6. Metrics and intervals.** Primary: log loss minus C0's log loss (negative means better than the constant), per arm, with a 99.17% month-block bootstrap interval (calendar months resampled across tickers; 10,000 resamples; Bonferroni over the 6 arms A1-theory, A1b, A2, B1, B2, B3). Neural arms are trained with 20 seeds; the bootstrap is conditional on those fitted models, and the standard deviation across seeds is reported next to each interval. Secondary: accuracy minus majority, and AUC. An "edge" is claimed for an arm only if the primary interval lies entirely below 0 and the arm passed the positive control.

**7. Predictions, set before any confirmatory data are read (probabilities in brackets).**
- V1. No arm has a primary interval entirely below 0 [80%]. If one does, it is reported with the survivorship caveat, and treated as unreplicated until a second window agrees.
- V2. A1b has lower test log loss than A1-theory by at least $5 \times 10^{-4}$ [65%], which would mean part of version 1's A1 deficit was the missing intercept.
- V3. The best attention arm (A1b or A2) is not better than the best of B1 to B3 by more than the larger of the two intervals' half-widths [75%].
- V4. All six arms pass the positive control [70%]. An arm that fails is dropped from V1 to V3 and listed as underpowered.
- V5. The standard deviation across training seeds of any Adam arm's test log loss is below $10^{-3}$ [70%]. If not, version 1's one-seed comparison was unreliable and that is reported.
- Kill: if no arm passes the positive control, the design cannot see a 54% edge and no "no edge" statement is made.

**8. Not covered, and not claimed.** No SNR dependence is tested on real data (there is no SNR proxy for returns). No trading result or edge claim. Survivorship bias applies to all 40 tickers. Other horizons, features, and the order-book and text stages are untouched.

**9. What changes elsewhere.** Nothing in T1 to T6, F1 to F3, G1, R1 to R4 or RESULTS 1 to 5. Version 2 results will be recorded as RESULTS 6 with misses, and the README's Stage 2B section will report both versions.


### AMENDMENT 16 (2026-12-15): protocol for numerical checks C1, C1b, C2, C3 and R2b (fixed before any of these runs)
**Status.** This entry fixes grids, estimators and decision rules that AMENDMENT 13, 13a and 14 left open. It is written and committed before any code for these checks is run. Nothing in the amendments' predictions or kill rules is changed; where they gave a threshold, it is used as written. Runs are made from a clean git worktree at the commit that holds the scripts, with outputs outside the worktree, so manifests say `dirty = false`.

**What I have already seen (so these are not blind).** (i) A spot check of the 2D CGMT program against exact QP solves at four cells, d = 300, six replications (NOTE of 2026-12-15): T=4 rho=1 alpha=0.6 and T=4 rho=2 alpha=1.5 agreed, T=2 rho=0 alpha=0.5 agreed, T=8 rho=1 alpha=0.3 was 10% low. (ii) The eight F3 cells (relative error to the prediction mean -0.55%, 7 of 8 negative). (iii) Stage 2B test results including R2 feasibility fractions at n_b = 1, 2, 3, 4, 6 (0.0925 excess over Gaussian at n_b = 4). Nothing else of these checks has been run.

**C1 (2D CGMT norm, key cosine, selection, test accuracy).**
- Grid: T in {4, 8}, rho in {0.5, 1, 2}, alpha in {0.4, 0.7} times alpha_c(rho, T), where alpha_c is the F3 formula (AMENDMENT 11) evaluated with 400,000 Monte Carlo draws; n = round(alpha d), d = 400, seeds 2000 to 2029 (30 per cell), a_v = a_k = rho, sigma = 1. 12 cells.
- Per seed: exact Att-SVM solve for the planted token (CLARABEL, as `src/attnmargin/svm.py`), then ||p||, cos(p, e_key), |p_val|/||p||, and on 2000 fresh sequences (seed 20,000,000 + seed) the selection F_test = P(argmax x^T p = planted token) and test accuracy at inverse temperature beta in {1, 4, infinity (argmax)} of the attention readout with head e_0.
- Prediction (no free parameters): the 2D program of AMENDMENT 13 section 2.1 (400,000 common-random-number draws; Monte Carlo error recorded), giving ||p||, cos, F_test and, by Corollary 3.3 with u_t = ||p||(Z_t + rho cos 1_{t=1}), the accuracy E Phi(rho s_1(beta u)/||s(beta u)||) at the three beta (800,000 draws).
- Decision: a (cell, metric) pair is within tolerance if the median over seeds is within 5% relative (norm), 0.03 absolute (cos, F_test) or 0.02 absolute (accuracy, AMENDMENT 14). C1 passes if at least 80% of the 12 x 6 pairs are within tolerance and the mean signed relative error of the norm over cells is below 10% in absolute value (AMENDMENT 13 kill rule). Otherwise C1 fails and the scalar reduction is reported as not confirmed at d = 400, with the cells that miss listed.

**C1b (finite-d offset of the feasibility boundary).**
- Setting: T = 2 (exact formula, no Monte Carlo: with w = g - B_tau, f(tau) = 0.5 [(a^2 + b^2) Phi(-a/b) - a b phi(a/b)], a = tau rho, b = sqrt(2 (1 + tau^2)), alpha_c = 1 / min_tau f), rho = 1, d in {200, 400, 800}, a_v in {rho, 0}, key amplitude rho. This is a deviation from "the F3 cells at d = 400": T = 2 makes the LP cheap enough to resolve a 0.25% shift, which T = 4 cells (about 25 min per 60 repetitions) cannot.
- Design: n on 25 equally spaced integers in [0.88, 1.12] times alpha_c d; the number of LP feasibility solves per (d, a_v) is 10,000 (d = 200), 20,000 (d = 400), 40,000 (d = 800), split evenly over the 25 n. Seeds 5,000,000 upward.
- Estimator: logistic regression of feasibility on n, n_50 = -b0 / b1, relative error e = n_50 / (alpha_c d) - 1, bootstrap standard error from 200 resamples of the solves.
- Prediction: d e = -2 for a_v = rho and d e = -1 for a_v = 0 (the noise block has d - 2 and d - 1 columns).
- Decision: C1b passes if, at d = 400 and 800 for both a_v, |d e - prediction| <= max(0.5, 2 SE(d e)), and the contrast d (e_{a_v = rho} - e_{a_v = 0}) averaged over d = 400, 800 is within 2 SE of -1. If d e is instead roughly constant across d but off the prediction, the 1/d scaling holds but the d - 2 explanation does not, and that is what will be reported. If d e grows with d, the shift is not O(1/d).

**C2 (local Att-SVM in OVER).**
- Replay OVER-test (n = 48, T = 24, d = 96, learning rate 2, 10^6 full-batch GD steps, float64, CPU, as `results/test_over_b4_rho*.json`) for rho in {0.1, 0.25, 0.5, 1, 2}, seeds 1000 to 1019, storing p at the snapshot grid {1, 2, 5} x 10^e up to 10^6.
- opt^GD_i = argmax_t x_it^T p_GD(10^6). Per seed: is SVM(opt^GD) feasible (LP), the cosine of p_GD(10^6) with p_mm(opt^GD) (CLARABEL), and whether opt^GD equals the planted token.
- Prediction (AMENDMENT 13): feasible in at least 18/20 seeds and median cosine above 0.80 at every rho. Kill: feasible in fewer than 10/20 seeds at some rho.
- D1 (descriptive, AMENDMENT 14 section 2; no threshold was set): for snapshots t >= 1000, least-squares fits of 1 - cos(p_GD(t), p_mm(opt^GD)) to a / log t and to a / t^0.5, and the trajectory of ||p_GD(t)|| / log t. Reported with the R^2 of each fit and no pass or fail.

**C3 (soft-margin Theorem 4).**
- C3a: d = 200, T = 8, alpha = 2.0 (n = 400), rho in {0.5, 1, 2, 4}, C-tilde in {0.5, 2, 8} (12 cells), seeds 3000 to 3019, a_v = a_k = rho. Exact soft-margin QP (CLARABEL). Per seed ||p||, cos(p, e_key), F_test and accuracy at beta = 1 on 2000 fresh sequences (seed 30,000,000 + seed). Prediction: the program Psi_soft of Theorem 4 (min over (c_k, r) of 0.5 (c_k^2 + r^2) + sup_beta {-r beta / 2 + alpha E max over the truncated cone of (<z, u> - r / (2 beta) ||z||^2)}, u = r g + c_k Xi_key - e_1), evaluated with 4,000 common-random-number draws and a batched projected-gradient solve of the inner problem. Collapse (predicted M* = 0) is called when the program minimiser has c_k^2 + r^2 < 10^-6; empirically p is called collapsed if ||p|| < 0.02. Decision (AMENDMENT 14 kill rule): C3a is refuted if the median ||p|| differs by more than 10% from the prediction (cells with nonzero prediction), or the median cos, F_test or accuracy by more than 0.05, in a systematic way, meaning in more than a third of the non-collapsed cells. Collapse cells are scored on whether prediction and data agree on collapse.
- C3b: UNDER-test (n = 512, T = 32, d = 8, eta = 8; config of `results/test_under_b4_rho*.json`), rho in {0.5, 1, 2, 4}, seeds 1000 to 1019. Replay GD to its stored final step to recover p_ERM, solve the soft-margin QP at C-tilde in {0.5, 2, 8, 32}, and report cos(p_ERM, p_soft), ||p_ERM|| / ||p_soft||, and the differences in top mass M, F_test and accuracy on 2000 fresh sequences. Descriptive; no threshold.

**R2b (range/volume mechanism, Stage 2B).**
- Data: the 20 test tickers, windows 2019-01-01 to 2024-12-30, standardised on the 2010 to 2018 training windows, exactly as `scripts/14_stage2b.py`; head e_0 (the return), opt = argmax_t y r_t. Batch sizes n_b in {1, 2, 3, 4, 6}, 4,000 random batches per condition (the earlier run used 400).
- Conditions: (a) all five features; (b1) return only; (b2) return, log(c/o), gap; (c1) each feature marginally rank-mapped to a standard normal; (c2) the log(h/lo) and z columns permuted jointly across the 20 days inside each window (return, log(c/o), gap unchanged); (d) Gaussian with the empirical covariance of the five standardised features. Reference nulls: i.i.d. N(0, I) with the condition's feature count, random labels, same T and n_b, 4,000 batches. Excess = feasibility(condition) - feasibility(null with the same number of features). For (d) the null is the five-feature i.i.d. Gaussian, and its excess is the part due to linear covariance alone.
- Prediction (AMENDMENT 14): the excess of (b2) and of (c2) at n_b in {3, 4, 6} is at most 0.02. Kill: at n_b = 4, the excess of (b1) or of (d) exceeds 75% of the excess of (a). Intervals: Wilson 99% on each fraction and a normal 99% interval on the difference of two fractions.
- Not tested: whether the real excess is a stable property of the market or specific to 2019 to 2024.

**Reporting.** Each check is written up as a RESULTS entry with all misses, in the order C1, C1b, C3, C2, R2b, whatever the outcome. Claims enter `CLAIMS.csv` only after the result files carry clean manifests.

### RESULTS 6 (2026-12-15): `C1`, `C1b`, `C2`, `C3a`, `C3b` and `R2b` scored (`results/checks/{c1,c1b,c2,c3a,c3b,r2b}.json`) plus Stage 2B LayerNorm/Pareto reconciliation (`results/checks/stage2b_reconcile.json`)

**Scope note:** `C1` (`results/checks/c1.json`), `R2b` (`results/checks/r2b.json`), and `C3a` (`results/checks/c3a.json`) all carry clean manifests (`dirty: false`, `git_sha: 0efbbc4`). The supplementary LayerNorm/Pareto reconciliation script (`scripts/25_reconcile_stage2b_layernorm_copula.py` -> `results/checks/stage2b_reconcile.json`) ran on the local tree (`dirty: true`, same `B = 4,000` test protocol) specifically to adjudicate between `results/ablation_multi.json` (`THEORY_NOTES.md` old Section 6) and `R2b`. `C1b`, `C2` and `C3b` ran later and are scored in the "RESULTS 6, addendum" below `AMENDMENT 16a` (items 4 to 6); `C1b` used the design revised in `AMENDMENT 16a`.

1. **`C1` (`results/checks/c1.json`, 12 cells $\times$ 30 seeds, `d = 400`, `2324.0 s`) — PASS:**
   - **Overall (`AMENDMENT 16` rule):** `70/72` (`97.2%` $\ge 80\%$ threshold) `(cell, metric)` pairs are within tolerance; mean signed relative error of `||p||` is **`+0.93%`** (`< 10%` kill limit). All 12/12 cells pass `cos` (`max |err| = 0.011 <= 0.03`), `F_test` (`max |err| = 0.005 <= 0.03`), and all 36 `Corollary 3.3` test-accuracy cells at $\beta \in \{1, 4, \infty\}$ (`max |err| = 0.0064 <= 0.02`).
   - **Misses recorded:** Two single-cell `norm` medians exceed `5%`: `T8_rho1_f0.7` (`2.6194` vs. `2.8367`, `-7.66%`, `95% CI [2.5060, 2.8067]`) and `T8_rho2_f0.4` (`1.4300` vs. `1.3518`, `+5.78%`, `CI [1.3702, 1.4831]`).
   - **Solver MC variance diagnostic:** The 400k finite-diff `SLSQP` baseline showed up to `+5.35%` prediction jitter between `seed=1` and `seed=11` at `T4_rho2_f0.7` (`4.0588` vs. `4.2761`). Another session reported a 2M-draw antithetic recomputation that removes this jitter; no script or result file in the repository backs it, so it is not counted as a result here. The scored C1 numbers above use the committed 4,000-seed prediction as run.

2. **`R2b` (`results/checks/r2b.json`, `B = 4,000`, `1244.5 s`) + Stage 2B reconciliation (`results/checks/stage2b_reconcile.json`, `B = 4,000`, `231.7 s`) — PASS & Hypothesis Adjudication:**
   - **Pre-registered `R2b` outcome (`AMENDMENT 16`):** `a_full` excess over i.i.d. Gaussian at $n_b = 3, 4, 6$ is `+0.1035, +0.0972, +0.0260`. Both `b2_signed3` (`+0.0097, +0.0090, +0.0097`) and `c2_shuffle_unsigned` (`-0.0075, +0.0167, +0.0080`) fall **$\le 0.02$ at all three $n_b$** (prediction passes). Both `b1_return_only` (`+0.0118` at $n_b = 4$) and `d_matched_cov_gauss` (`+0.0042` at $n_b = 4$) stay far below `75%` of `a_full` (kill rule clear). Wait-note: `c1_rank_gauss` jumps to `+0.2105` ($n_b=3$), `+0.1742` ($n_b=4$), `+0.0500` ($n_b=6$).
   - **Adjudication against `results/ablation_multi.json` (`THEORY_NOTES.md` Section 6):**
     - **Kicked out:** Section 6's prior claim that marginal heavy-tailed norms drive Stage 2B's excess and dependence plays no role is refuted. In `stage2b_reconcile.json`, symmetric zero-mean heavy tails (`pareto2_symmetric`, `CV = 1.20`: `+0.0010, +0.0095`; `t_df3`: `-0.0098, +0.0173`) yield zero excess at $n_b=3,4$, whereas `pareto2_script20`'s `+0.0450`/`+0.0423` came solely from one-sided right-skewed `x - median` draws (`mean = +0.586`, `cos = +0.071`). Meanwhile real heavy tails without same-day `(log(H/L), z)` coupling (`real_shuffle_unsigned`: `+0.0028`) collapse to zero, and zero-heavy-tail Gaussian copulas (`real_rank_gauss`: `+0.1760`; synthetic `gauss_absr_copula`: `+0.1270` at $n_b=4$) reproduce and amplify Stage 2B.
     - **Reconciled (why LayerNorm still eliminates the real excess):** Relative to matched spherical `ln_iid_gauss`, per-token LayerNorm (`x_t / ||x_t||_2`) completely eliminates the excess on `ln_real_full` (`-0.0098` [$n_b=3$], `-0.0003` [$n_b=4$]), `ln_real_rank_gauss` (`+0.0057`, `+0.0043`), and `ln_gauss_absr_copula` (`+0.0032`, `+0.0030`). Because $|r_t|$ co-moves *jointly* with `(log(H/L), z)` (`opt_norm/win_med = 1.90` real, `1.50` rank-gauss), normalizing by $\|x_t\|_2$ penalizes extreme-$|r_t|$ days in the denominator and pulls them back inside the sphere bulk alongside moderate-return positive-range days (`docs/THEORY_NOTES.md` Section 6 updated).

3. **`C3a` (`results/checks/c3a.json`, `d = 200, T = 8, alpha = 2.0`, 12 cells $\times$ 20 seeds `3000..3019`, `523.15 s`) — not refuted (`AMENDMENT 16` rule: kill only if more than 1/3 of cells miss; exactly 1/3 miss, all at $\rho = 1$):**
   - **Collapse (`3/3` match):** At $\rho = 0.5$ (`C in {0.5, 2, 8}`), `soft_program` predicts collapse (`true`) and all three empirical norm medians collapse below `0.02` (`1.98e-9`, `1.07e-9`, `7.44e-10`), with empirical accuracy `0.5737` matching $\Phi(0.5/\sqrt{8}) = 0.5702$. Note: `0efbbc4` recorded unguarded `cos = ±1.0` / `pred.F_test` (`0.0567`/`0.2361`) from `~1e-11` residual jitter and `selection_rate = 0.177` from `~1e-9` QP directions; fixed post-run (`cos = 0.0` when `||p|| < 1e-3` / `< 1e-6`, `F_test = 1/T`) in `src/attnmargin/cgmt.py` and `scripts/24_check_c3.py`.
   - **Non-collapsed cells (`9` cells):** All `9/9` pass `cos` (`max |err| = 0.0168`), `F_test` (`max |err| = 0.0092`), and `acc_beta1` (`max |err| = 0.0027`) within `0.05`. At $\rho \in \{2, 4\}$ (`6/6` cells), norms agree within `1.2%`. At $\rho = 1$ (`3/9 = 1/3` cells, not exceeding `AMENDMENT 16`'s `> 1/3` kill threshold), norms miss the `N = 4,000` `seed=1` reference by `-17.4%` (`0.0461` vs `0.0558`), `-17.5%` (`0.1846` vs `0.2236`), and `-10.4%` (`0.3737` vs `0.4171`), whereas `seed=2` (`norm_seed2`: `0.0466`, `0.1864`, `0.3777`) matches all three to `1.1%` (`0/9` misses grid-wide vs `seed=2`). `C1b`, `C2` and `C3b` are scored in items 4 to 6 of the "RESULTS 6, addendum" below `AMENDMENT 16a`.

### AMENDMENT 16a (2026-12-15): C1b cost overrun, revised design, and what was seen before it
**Why.** The C1b design of AMENDMENT 16 cannot be run: the cost of one feasibility LP grows about like $d^3$, and the first cell (d = 200, 10,000 solves per $a_v$) took 28 minutes on 18 workers, which extrapolates to about 7 hours for d = 400 and over 100 hours for d = 800. I stopped my own C1b job (by process id) during d = 400.

**What I saw before writing this entry (so the revised design is not blind).** The unsaved d = 200 run printed, per $a_v$ (logistic estimator; isotonic cross-check in brackets): $a_v = \rho$: $d\,e = +0.54 \pm 0.20$ (+0.74); $a_v = 0$: $+0.69 \pm 0.19$ (+0.16). Earlier, two unregistered smoke runs at d = 100 with 1,500 solves each gave $d\,e$ = +0.43 and +0.70 (logistic). The AMENDMENT 16 predictions were $-2$ ($a_v = \rho$) and $-1$ ($a_v = 0$), so d = 200 already misses both by more than $\max(0.5, 2\,\mathrm{SE})$. The raw d = 200 data were not saved (the file is written at the end), so those printed numbers are not manifest-backed and will be rerun.

**Revised design (nothing in the predictions or the decision rule changes).**
- d in {100, 200, 400} (d = 800 dropped as unaffordable); solves per $a_v$: 8,000, 10,000, 12,000; the rest as in AMENDMENT 16 (T = 2, rho = 1, 25 values of n over $\pm 12\%$, logistic estimator with isotonic cross-check, 200 bootstrap resamples).
- Solver: HiGHS interior point (`highs-ipm`) instead of the default simplex, 3 to 5 times faster. On 120 test instances at d = 100 around the boundary the two methods never disagreed on feasible versus infeasible; simplex returned status 4 ("numerical difficulties", counted as infeasible) in 24 of them where interior point returned a clean infeasible status. A status other than feasible or infeasible is excluded and counted in the output as `lp_errors`.
- Decision rule: unchanged as written for d = 400, now with the missing d = 800 treated as not run. Since d = 200 was already seen to miss, the verdict that will be reported is by the d = 400 row together with the scaling of $d\,e$ across d = 100, 200, 400.
- What would be reported if $d\,e$ is roughly constant at about +0.5: the finite-d offset is of order 1/d but positive and small, so the $-2/d$ (columns-removed) account does not explain the F3 bias, and the F3 bias remains unexplained.

Changes none of the earlier predictions, tolerances or kill rules.

### RESULTS 6, addendum (2026-12-15): `C1b`, `C2` and `C3b` scored; supersedes the "remain unrun / pending" statements in RESULTS 6 above
All three result files carry clean manifests (`dirty: false`): `c2.json` and `c3b.json` at git `0efbbc4`, `c1b.json` at `50e9ae6`. Scored against `AMENDMENT 16` and `AMENDMENT 16a`.

4. **`C1b` (`results/checks/c1b.json`, T = 2, rho = 1, d in {100, 200, 400}, 8,000 / 10,000 / 12,000 solves per $a_v$, `highs-ipm`, 0 LP errors, 7,300 s) — FAIL (prediction refuted).** $d\,e$ (logistic estimator, bootstrap SE), predicted $-2$ for $a_v = \rho$ and $-1$ for $a_v = 0$:

   | d | $a_v = \rho$ | $a_v = 0$ |
   |---|---|---|
   | 100 | +0.34 ± 0.15 | +0.24 ± 0.14 |
   | 200 | −0.01 ± 0.20 | −0.15 ± 0.19 |
   | 400 | +0.19 ± 0.30 | −0.11 ± 0.32 |

   - Rule at d = 400: $a_v = \rho$ misses by 2.19 against a tolerance of 0.61; $a_v = 0$ misses by 0.89 against 0.63. Both miss. The contrast $d(e_\rho - e_0)$ is +0.30 at d = 400 (predicted $-1$, about 2.9 SE away); averaged over d = 200 and 400 it is +0.22 (about 4 SE away). The d = 800 row of `AMENDMENT 16` was not run (dropped in `AMENDMENT 16a`), so the rule is applied to d = 400 only.
   - $d\,e$ is flat near 0 and does not grow with d. By the pre-stated reading: the offset is $O(1/d)$ or smaller, and the $d - 2$ columns account is refuted in this setting. The isotonic cross-check agrees (all $|d\,e| \le 0.55$).
   - Consequence: the $-0.5\%$ bias in `RESULTS 5` (F3, T = 4) is not explained by the noise-column count. Caveats: C1b is T = 2, F3 is T = 4; the d = 200 printed numbers in `AMENDMENT 16a` were a first look at this same quantity and are superseded by this run.

5. **`C2` (`results/checks/c2.json`, 5 rho values $\times$ 20 seeds, GD replay of the stored OVER-test runs, replay matches stored norms to 0.0, 10,702 s) — PASS.** Feasible 20/20 at every $\rho \in \{0.1, 0.25, 0.5, 1, 2\}$ (rule: at least 18/20; kill below 10/20). Median final cosine to the local-SVM direction: 0.9939, 0.9937, 0.9936, 0.9940, 0.9933 (rule: above 0.80). Descriptive items:
   - Fraction of runs whose selected token equals the planted token: 0.031, 0.042, 0.063, 0.156, 0.552 at the five $\rho$. High cosine to the local SVM does not mean the planted token is selected at small $\rho$.
   - D1 rate fits ($R^2$, inverse-log vs inverse-sqrt in t, median over seeds): 0.66 vs 0.45, 0.70 vs 0.23, 0.69 vs 0.07, 0.65 vs 0.55, 0.61 vs 0.38. The log form is ahead at every $\rho$, but $R^2$ is moderate (0.61 to 0.70), so this is suggestive only.

6. **`C3b` (`results/checks/c3b.json`, UNDER-test replay, rho in {0.5, 1, 2, 4}, 20 seeds, C-tilde in {0.5, 2, 8, 32}, 6,166 s) — descriptive, no threshold.**
   - At rho in {0.5, 1, 2} the soft-margin program returns $p \approx 0$ (norm $10^{-9}$ to $10^{-13}$) at every C-tilde, while the trained model does not collapse (median norm 1.64, 1.88, 4.37; accuracy 0.521, 0.584, 0.775 vs 0.534, 0.570, 0.646 for the collapsed soft solution). The cosines reported in these cells come from numerical jitter and carry no information.
   - At rho = 4, the only non-degenerate case: cos(ERM, soft) = 0.986, 0.988, 0.987, 0.986 for C-tilde = 0.5, 2, 8, 32; norm ratio ERM/soft = 8.6, 6.4, 5.6, 5.3 (falling as C-tilde grows); $F_{\mathrm{test}}$ 0.952 vs 0.957 to 0.956; accuracy 0.982 vs 0.995 to 0.997.
   - Consequence: at these C-tilde values the soft-margin QP does not describe the trained non-convex model below rho = 4. `Theorem 4` stays scoped to the convex QP.

### AMENDMENT 17 (local protocol, 2026-12-15, Stage 2A: Frozen-embedding tasks, selectability test with permutation null)

The December 15 local protocol is preserved here as a separate design. The December 16 Stage 2A protocol and its reported results are recorded in upstream AMENDMENT 18 and RESULTS 7.

This amendment defines the Stage 2A falsifiable hypotheses and experimental protocol. *(Originally written as `AMENDMENT 14` on the same date; renumbered to 17 when rebasing onto `origin/main`, which had independently added `AMENDMENT 14`, `15 (DRAFT)`, and `16`. Content unchanged.)*

#### Question

Do frozen contextual embeddings from pre-trained encoders exhibit spurious token selectability due to anisotropy and heavy-tailed token norms, and does this selectability persist after applying geometry transforms (L2-normalization and All-but-the-Top PCA)?

#### Regimes and splits

- **Datasets:** SST-2 (positive control), Financial PhraseBank (sentences_allagree, binary filtered)
- **Encoders:** `sentence-transformers/all-MiniLM-L6-v2` (384-d, 6 layers), `ProsusAI/finbert` (768-d, BERT-base), `static_random_384` (lexical control)
- **Token extraction:** Last-layer token hidden states, T_max = 48, drop sequences with < 6 non-special tokens
- **Stratified split:** 40/40/20 into `split_v` (probe fitting), `split_svm` (SVM optimization), `split_test` (fresh-data evaluation)
- **Seeds:** 5 seeds (0..4), 1000 bootstrap resamples for 95% CIs

#### Geometry transforms

| Name | Description |
|------|-------------|
| `raw` | Unmodified token embeddings |
| `l2_norm` | Per-token x / (||x||_2 + 1e-12) |
| `abtt` | Subtract corpus token mean, project out top k=3 PCs (fit on `split_v`), L2-normalize |

#### Three-tier nulls

| Name | Description |
|------|-------------|
| `gaussian` | i.i.d. N(0, I_d) matched to (n_b, T_i, d) |
| `perm_tok` | Real frozen embeddings with opt_i sampled uniformly from non-special tokens |
| `perm_y` | Permute labels y_i across sequences, refit v on permuted `split_v`, recompute opt_i |

#### Non-vacuous metrics (avoiding Section 5's d >= T - 1 trap)

- **Full-d metrics:** Normalized margin gamma = (||p_mm||_2 * mean_norm)^-1, hard-margin feasibility, fresh-data test selection F_test(p_mm)
- **Phase-matched feasibility:** Project embeddings via fixed PCA basis (fit on `split_v`) to d_eff = 32, sweep n_b across alpha_c(0, T_bar) * d_eff (at least 5 n_b values spanning feasible to infeasible) with B = 200 batches per seed
- **Soft-margin slack (Section 4):** For alpha > alpha_c, solve Section 4 convex QP with C_tilde = 1.0, record mean slack (1/n_b) * sum xi_i

#### Lexical control

- **`static_random_384`:** Deterministic token-ID hash to fixed N(0, I_384 / sqrt(384)) vectors, run through exact same pipeline (`raw` and `l2_norm`)

#### Falsifiable hypotheses

##### H2A-1 (Geometry Confound / Section 6 Transfer)

On `raw` last-layer frozen embeddings, `perm_tok` feasibility and normalized margin exceed the matched `gaussian` null due to anisotropy and heavy-tailed token norms; applying `l2_norm` (QK-Norm) and `abtt` (All-but-the-Top, k=3) reduces `perm_tok - gaussian` excess toward zero.

**Prediction:** For both encoders on both datasets, the paired bootstrap 95% CI for `perm_tok - gaussian` in gamma and F_test should be strictly positive for `raw`, and should contain zero or be negative for `l2_norm` and `abtt`.

##### H2A-2 (True Label-Aligned Selectability)

On SST-2 (positive control) and Financial PhraseBank, `real` beats `perm_y` on normalized margin gamma, phase-matched feasibility, and fresh-data selection F_test(p_mm) even after `l2_norm` and `abtt`.

**Prediction:** For both encoders on both datasets, the paired bootstrap 95% CI for `real - perm_y` in gamma and F_test should be strictly positive for all transforms.

##### H2A-3 (Contextual vs. Lexical Control)

Contextual encoders (`all-MiniLM-L6-v2`, `ProsusAI/finbert`) outperform `static_random_384` on `real - perm_y` test selection F_test(p_mm).

**Prediction:** For both SST-2 and Financial PhraseBank, the paired bootstrap 95% CI for `contextual - static_random` in F_test should be strictly positive.

#### Experimental protocol

1. **Pre-registration:** All hypotheses, transforms, nulls, and metrics are pre-registered in this amendment.
2. **Data loading:** Download datasets and encoders on first run; record provenance in `docs/STAGE2A_PROVENANCE.json`.
3. **Token extraction:** Extract last-layer token embeddings with fixed max length T_max = 48; strictly strip [CLS], [SEP], [PAD] tokens before any geometry transform, opt selection, or Att-SVM solve.
4. **Geometry transforms:** Apply `raw`, `l2_norm`, or `abtt` to token embeddings.
5. **Leakage-free split:** Stratified 40/40/20 split into `split_v`, `split_svm`, `split_test` (per seed, 5 seeds).
6. **Probe fitting:** Fit L2-regularized logistic regression probe v on mean-pooled `split_v` embeddings.
7. **Opt computation:** On `split_svm` and `split_test`, define opt_i = argmax_t (y_i * (v^T x_it)) over non-special tokens.
8. **Null experiments:** Run `gaussian`, `perm_tok`, and `perm_y` nulls with fresh probe fitting for `perm_y`.
9. **Metrics computation:** Compute gamma, feasibility, and F_test for each null.
10. **Bootstrap CIs:** Compute paired bootstrap 95% CIs (1000 resamples) for all paired differences.

#### Provenance tracking

All downloaded models and datasets must record:
- Exact Hugging Face commit hash
- License from model/dataset card
- SHA256 checksums of downloaded weight files

Record in `docs/STAGE2A_PROVENANCE.json`.

#### Code structure

- `src/attnmargin/stage2a.py`: Core Stage 2A implementation
- `scripts/19_stage2a_frozen.py`: Main Stage 2A runner
- `tests/test_stage2a.py`: Unit tests for Stage 2A
- `results/stage2a/`: Output directory for Stage 2A results
- `cache/stage2a/`: Cache directory for extracted embeddings

#### Verification

1. Run `pytest tests/test_stage2a.py` to verify no [CLS]/[SEP]/[PAD] leakage, proper ABTT fitting on `split_v` only, and deterministic reproducibility.
2. Run full Stage 2A sweep with `python scripts/19_stage2a_frozen.py --encoder <encoder> --dataset <dataset> --transform <transform> --null_type <null_type> --seed0 0 --n_seeds 5 --out results/stage2a/<config>.json`
3. Compute paired bootstrap 95% CIs for `real - perm_y`, `perm_y - perm_tok`, and `perm_tok - gaussian`.
4. Update `CLAIMS.csv` and write results summary in `results/stage2a/SUMMARY.md`.

### AMENDMENT 17 (2026-12-16): Stage 2B version 2 put in force, and clarifications to AMENDMENT 15
**Approval.** On 2026-12-16 the user wrote "do 2A-C, dont worry about the plan, and do whatever downloads are the most impressive/gives most to talk about". I read that as approval of AMENDMENT 15 as drafted and of the yfinance fetch it needs. AMENDMENT 15 is therefore in force from this entry. Nothing has been fetched and no version-2 code has been written when this entry is committed.

**Disclosure.** My training data may include broad news about 2025 and 2026 markets. I have not read any 2025 or later price in this project, and no numbers from memory are used.

**Clarifications that change no prediction, tolerance or kill rule.**
1. Version-2 files go to `data/prices_v2/` with `data/MANIFEST_v2.json`; the version-1 files are not touched. The fetch covers the 40 tickers named in AMENDMENT 15 from 2009-06-01 to the last complete trading day on the fetch date. Where a ticker has data before 2010 only partly, it is used as-is; a ticker with fewer than 1,500 rows before 2019 is dropped and the drop is recorded.
2. Early stopping: for an Adam configuration with epoch cap 40, the fit is run once with patience 5 and the best-validation epoch is kept; the caps 5 and 15 read off the same run (the epoch of best validation loss within the first 5 or 15 epochs), because the runs share seed, initialisation and batches. This is exactly what separate runs would give.
3. Positive control: the configuration of each arm is the one chosen on the real dev labels. For each of the 20 label draws every arm is refitted (3 seeds for Adam arms) on the dev training window with the replaced labels. An arm "detects" the edge in a draw if the upper end of the 99.17% month-block interval for its validation log loss minus C0's is below 0.
4. Intercept of A1b: one scalar added to the logit, trained jointly with $p$ by full-batch GD from 0.
5. Confirmatory training uses all 40 tickers, 2010-01-01 to 2018-12-31, standardised with training-window moments. The 20 Adam seeds give per-sample loss averaged over seeds; the bootstrap is conditional on those fits.
6. The test sample for every window is its label date (the next trading day); the primary window is label dates from 2025-01-01.
7. Results are recorded as RESULTS 7 (RESULTS 6 is used by the numerical checks).

### AMENDMENT 18 (2026-12-16): Stage 2A, frozen text embeddings (written before any download or code)
**What I have seen.** Nothing from any text dataset or embedding model. I know from the literature that sentence encoders have anisotropic token geometry and that SST-2 accuracy of a linear probe on frozen features is in the high 80s, so some predictions below are not blind to that.

**Question.** On real contextual tokens, (a) are token clouds more or less selectable (Att-SVM feasible) than Gaussian clouds, and why; (b) does one-layer attention beat mean pooling when the signal is concentrated in a few tokens; and (c) do the two SNR dials of the theory (dilution of the signal among distractor tokens, and label noise) change that in the direction the theory and the time-series paper imply.

**Encoders (frozen, last-layer token states, special tokens removed, at most T = 32 word pieces).** E1: `sentence-transformers/all-MiniLM-L6-v2` (d = 384, Apache-2.0 per model card, to be checked). E2: `ProsusAI/finbert` (d = 768, fine-tuned for financial sentiment, so its tokens are already label-informative). E0, a control: the static word-piece embedding matrix of E1 (no context). Licences and file SHA-256 are recorded in `docs/STAGE2A_PROVENANCE.json` and the cache is `cache/stage2a/` (gitignored, not redistributed).

**Datasets (Hugging Face Hub, binary tasks; neutral class dropped and the count reported).** (1) SST-2 (GLUE): train phrases subsampled to 20,000 with a fixed seed, split 80/20 into train and dev by sentence id where available; test = GLUE validation (872 sentences). (2) Financial PhraseBank, 50%-agreement subset, positive vs negative (CC BY-NC-SA 3.0, research use, not redistributed): random split 60/20/20 with a fixed seed. (3) Twitter Financial News Sentiment (`zeroshot/twitter-financial-news-sentiment`, MIT): bullish vs bearish; test = the provided validation split, dev = 20% of the provided train split. If a dataset cannot be obtained in a standard file form, I substitute the nearest alternative and record it in an AMENDMENT 18a before any model sees it. Test sets are small (a few hundred to about 900 sentences), so intervals are wide and this is stated up front.

**Arms (logistic loss, same standardised tokens, p initialised at 0 so attention starts as mean pooling).** C0 constant (training prior). M1 mean pool + linear. M2 attention: logit $= u^\top \sum_t \mathrm{softmax}(X p)_t x_t + b$ with learned $u, p, b$. M3 MLP (64 hidden) on mean pool. M4 per-dimension max pool + linear. Equal tuning: 6 configurations per arm (learning rate $\{10^{-3}, 3\times10^{-3}, 10^{-2}\}$ $\times$ weight decay $\{0, 10^{-3}\}$), 3 seeds, early stopping with patience 5 and cap 40 epochs, chosen by mean dev log loss, ties within $10^{-4}$ to the smaller learning rate. Test data are scored once, with the chosen configurations refit on train + dev with 20 seeds.

**SNR dials (applied to train and dev only; test is always clean and undiluted... except dilution, which is applied to test too since it changes the input).**
- Label noise $q \in \{0, 0.2, 0.4\}$: each train and dev label is flipped with probability $q$ (fixed seed).
- Dilution $k \in \{0, 64\}$: $k$ distractor tokens, drawn from tokens of random other sentences of the same split and encoder, are added to every sentence (train, dev and test), with random positions; $T \le 96$.
Primary grid: 2 encoders (E1, E2) $\times$ 3 datasets $\times$ $q \times k$ = 36 cells. E0 is run only at $q = 0$, $k \in \{0, 64\}$ for the selectability part.

**Selectability measurement (no training).** The score direction $w$ is the logistic-regression direction on mean-pooled train embeddings; for a test sentence the target token is $\mathrm{opt}_i = \arg\max_t y_i (w^\top x_t)$ (as in Stage 2B). A batch of $n_b$ sentences is feasible if one $p$ makes every target token beat all others in its sentence (LP). $n_b \in \{16, 32, 64, 128, 256\}$, 200 random batches per cell, 99% Wilson intervals. Conditions: real E1, real E2, real E0, isotropic Gaussian tokens with the same $d$ and the empirical sentence-length distribution (G-iso), Gaussian with the covariance of the real tokens (G-cov), and real tokens with labels permuted within the test set.

**Predictions, set now (probability in brackets).**
- P-S1. At the $n_b$ nearest the feasibility transition of G-iso, real E1 and E2 are more often feasible than G-iso by at least 0.10 [65%]; E0 (static) by less than E1 [70%].
- P-S2. G-cov removes at least 70% of that excess [55%]. If it does not, the excess is not a covariance effect.
- P-S3. Permuting labels changes the feasible fraction by at most 0.05 at every $n_b$ [75%]: selectability is a property of token geometry, not of the labels, as found for returns.
- P-A1 (clean). At $q = 0, k = 0$ attention is not better than mean pool: the 99% interval of M1 minus M2 test log loss includes 0 or is negative in at least 4 of the 6 encoder-dataset cells [65%].
- P-A2 (dilution). At $q = 0$, the gap (M1 minus M2 log loss, positive means attention better) is larger at $k = 64$ than at $k = 0$, with the interval of the difference above 0, in at least 4 of 6 cells [70%].
- P-A3 (label noise). At $k = 64$, the gap at $q = 0.4$ is smaller than at $q = 0$ in at least 4 of 6 cells and its interval includes 0 in at least 5 of 6 cells [70%].
- P-A4 (selection). Median top-token attention mass of M2 at $q = 0, k = 64$ exceeds that of a copy trained on permuted labels by at least 0.05, and at $q = 0.4$ by less than 0.02 [60%].
- Kill / limits: if M2 is within its interval of M1 in all 36 cells, the report says attention gave no measurable benefit over mean pooling on frozen text tokens in any regime tried, which would count against "attention helps when its theory applies" and not for "low SNR explains degeneration". Every cell is reported, misses included.

**Not covered.** Fine-tuned encoders, longer contexts, generative LMs, and forward-return labels for headlines (no suitable open dataset chosen). Label noise is not feature noise. No trading claim.

### AMENDMENT 19 (2026-12-16): Stage 2C, limit-order-book windows (written before any feature or code)
**Data (already on disk, no download).** The Nasdaq ITCH 5.0 event files extracted by the sibling project `lobreplay` (`data/events/*.npy`, tickers AAPL, MSFT, INTC, AMZN, GOOGL). Splits follow `lobreplay`: dev days 2019-01-30 and 2019-03-27; test days 2019-07-30, 2019-08-30, 2019-10-30, 2019-12-30 and 2020-01-30. Those test days were already used by `lobreplay` for a different question (market-making P&L); no label or return from them has been used here. The books are rebuilt with the `lobreplay` reference book (read-only import), regular session 09:45 to 15:45 ET.

**What I have seen.** From `lobreplay`: AAPL, MSFT and INTC are tight names (spread 1 to 2 ticks) and AMZN and GOOGL are wide (50 or more ticks), so the label balance at short horizons will differ by name. Nothing about price direction.

**Tokens and labels.** A snapshot after every 8th book-changing message; token features (D = 20): for the best 5 levels per side, price offset from the mid in ticks, and $\log(1 + \text{size})$. Per-ticker standardisation with dev-day moments. A window is $T = 32$ consecutive snapshots (256 messages); windows start every 64 messages. Label: sign of the mid-price change over the next $h$ messages, windows with zero change dropped; $h \in \{16, 128, 1024, 8192\}$. The horizon is the SNR dial (predictability decays with $h$).

**Arms (logistic loss).** C0 constant. B1 logistic on the last snapshot. B2 MLP (64 hidden) on the last snapshot. B3 mean pool + linear. B4 MLP on the flattened window. A2 attention (learned $u, p, b$, $p$ initialised at 0). One model for all tickers (per-ticker standardised). Tuning as in AMENDMENT 18 (6 configurations, 3 seeds, early stopping), train on the first dev day, validate on the second; the chosen configuration is refit on both dev days with 20 seeds; test days scored once.

**Intervals.** Log loss minus C0, pooled over tickers, with a 99% block bootstrap (blocks of 5 minutes, resampled across test days, tickers and time; 10,000 resamples), plus the same by spread regime (tight vs wide). Also accuracy minus majority.

**Predictions, set now.**
- P-C1. At $h = 16$ the best arm beats C0 with an interval entirely below 0, pooled and in the tight regime [90%]. The improvement at $h = 8192$ is below 25% of that at $h = 16$ [65%].
- P-C2 (degeneration at high SNR). At $h = 16$, A2 is not better than the better of B1 and B2 by more than 0.002 nats [70%]. If this holds at $h = 16$ it holds at every $h$ [75% conditional]. If it holds, attention does not degenerate here because of low SNR: it degenerates to a last-snapshot model at the highest SNR available.
- P-C3. Median attention mass of A2 on the last 4 of 32 tokens is at least 0.5 at $h = 16$ and below 0.3 at $h = 8192$ [55%].
- Selectability (descriptive, no prediction): Att-SVM feasibility of $n_b \in \{1, 2, 4, 8\}$ windows with target token $\arg\max_t y_i (w^\top x_t)$, $w$ from dev-day logistic regression on the last snapshot; real vs time-shuffled tokens vs Gaussian of the same $d$ and $T$. Here $d = 20 < T - 1$, so single-window feasibility is not vacuous, unlike text.
- Kill / limits: if no arm beats C0 at $h = 16$ the data carry no short-horizon signal at this feature set and no attention statement is made. Five test days and five tickers give wide intervals; dependence within a day is handled by blocks, not removed. No trading claim: no costs, queue position or latency are modelled here (see `lobreplay` for those).

**Not covered.** Message-level features (order flow events as tokens), other markets, other depths, and longer windows.

### AMENDMENT 17a (2026-12-16): Stage 2B version 2, what was seen in smoke runs, and a second positive control
**Seen before the confirmatory run.** (1) The yfinance fetch finished (60 tickers to 2026-12-15; the 40 test tickers' 2025 and later returns were not read, only counted). Returns on dates present in both fetches agree to about 1e-6, so Yahoo's revisions to 2010 to 2024 history are negligible. (2) A full dev-tuning run (`scripts/30_stage2b_v2.py --stage dev`, not scored) showed all six arms at or slightly above C0's validation log loss (C0 0.6918; best arm 0.6919). (3) A 2-draw smoke test of the positive control of AMENDMENT 15 showed that only B2 and B3 (which see the flattened window) detect an edge placed in the **last** token's return; A1, A1b, A2 and B1 do not, because they have no positional information and cannot single out the last day. This is a flaw of the control as drafted, not of those arms.
**Change.** The control of AMENDMENT 15 is run as written (`last`) and reported with its per-arm detection counts. A second control (`content`) is added, defined the same way but with $z$ the standardised return of the token with the largest standardised log-range in the window, which an attention arm can select by content. The rule of AMENDMENT 15 (an arm that detects in fewer than 16 of 20 draws is "underpowered" and its null is not interpreted) is applied to each control; the report states which arms pass which. V4 is scored on `content`; the `last` result is reported next to it. This addition was made after the smoke test above and is labelled so.
**Epoch rule for confirmatory fits.** Adam arms are refit on the full 2010 to 2018 window for the median best epoch of the 3 dev seeds under the chosen cap (no validation data at that stage).

### AMENDMENT 18a (2026-12-16): Stage 2A, what was seen and clarifications (before any scored run)
**Seen.** Sizes and class balance of the splits only (Financial PhraseBank positive vs negative is about 74% positive, so its majority baseline is high and log loss versus C0 is the main metric there). One 2-cell dev smoke test (E1, FPB, $q = 0$, $k \in \{0, 64\}$, not scored) gave dev log loss 0.18 for attention against 0.28 for mean pool at $k = 0$ and the reverse at $k = 64$ (0.44 vs 0.33). That is the opposite of P-A2 and may indicate P-A1 will miss; the predictions are not changed.
**Clarifications, no prediction or kill rule changed.** (1) Dilution: distractor token indices are fixed per sentence from the sentence's own split pool (a different fixed seed per split). In the AMENDMENT 18 sentence on the dials, the intended reading is: label noise touches train and dev labels only; dilution touches train, dev and test inputs. (2) SST-2 train is made of phrases (about 11 tokens) and the test of full sentences (about 22 tokens), a distribution shift that is reported, not removed. (3) Selectability: 100 batches per cell instead of 200 (cost; the LP at $d = 384$ and 768 takes seconds); for E2 ($d = 768$, transition near $n_b \approx 250$ to 370) the extra size $n_b = 384$ is added and labelled exploratory. The target-token direction $w$ is a ridge regression ($\lambda = 1$) on standardised mean-pooled train embeddings, not a logistic regression; the Gaussian conditions use a random label and the same $w$. LP solver: HiGHS interior point. (4) Test refits use 10 seeds instead of 20 (cost); seed standard deviations are reported. (5) Mini-batch 256, Adam; standardisation with train-token moments.

### AMENDMENT 19a (2026-12-16): Stage 2C, what was seen and clarifications (before any scored run)
**Seen.** A smoke dev run with at most 300 windows per ticker-day at $h = 16$ (not scored): the last-snapshot models (B1, B2) reach dev log loss about 0.60 against 0.693 for C0, the mean-pool arm (B3) 0.690, the flattened MLP (B4) 0.651 and attention (A2, $p$ starting at 0) 0.688, i.e. about the mean-pool value. So there is strong short-horizon signal in the last snapshot, and with the pre-registered training budget attention does not move away from mean pooling. This makes P-C2 true by construction if it persists (A2 is worse than the last-snapshot models), and the informative statement is then that attention does not find the last snapshot within the budget. I add one descriptive arm, **A2-last** (attention whose $p$ is initialised so that the last snapshot gets most of the weight: $p$ initialised to $c\,\hat w$ with $\hat w$ the dev-day last-snapshot logistic direction and $c$ chosen so the last token has weight 0.5 at initialisation); it is labelled exploratory, tuned with the same grid, and does not enter P-C1 to P-C3.
**Clarifications.** (1) The time-shuffled-token control of AMENDMENT 19 is invalid: the Att-SVM constraints do not depend on token order (the softmax is permutation invariant), so shuffling time cannot change feasibility. It is replaced by a pool control (tokens drawn independently from the pool of all test snapshots of the same ticker-days) and a Gaussian control with the covariance of the real tokens. (2) Mini-batch 1024; the window-selection stride is 8 snapshots; zero-change labels are dropped as stated. (3) The direction $w$ for the selectability target is the mean over seeds of the B1 weight vector fit on the dev days at the same horizon. (4) Blocks are 5-minute buckets of the snapshot time stamps, per ticker and day.

### AMENDMENT 19b (2026-12-16): Stage 2C, a smoke run touched test windows; the extra arm is A2P, not A2-last
**Disclosure (the test days were read once before the scored run).** While checking the pipeline I ran `scripts/31_stage2c.py --stage test` with at most 300 windows per ticker-day, horizon 16, 2 seeds and a chosen-configuration file from the dev smoke run. It printed pooled test log loss minus C0 of about −0.06 (B1, last snapshot), −0.05 (B2), −0.005 (B3), +0.010 (B4), +0.003 (A2) and −0.013 (A2P), with the wide names near or above 0. These come from 7,500 windows and 2 seeds, were not saved, and are not used. The scored run uses all windows and 20 seeds. Predictions P-C1 to P-C3 were written before this and are unchanged, but they are no longer blind at $h = 16$.
**Change.** The extra arm of AMENDMENT 19a (A2-last) cannot work: with no positional input, attention cannot single out the last snapshot because consecutive snapshots are nearly identical. It is replaced by **A2P**: attention whose keys and values include one extra input, the window position scaled to $[-1, 1]$. It is exploratory, tuned with the same grid, and does not enter P-C1 to P-C3. That plain A2 will track mean pooling at short horizons is expected for this reason: it is a statement about the architecture (exchangeable tokens), not about SNR.

---

### RESULTS 7 (2026-12-17, corrected): Stage 2B v2, Stage 2C and Stage 2A (6 of 6 cells; selectability P-S1..S3 pending)
*Supersedes the earlier draft of this entry (5 of 6 cells, dirty manifest, an overstated P-A1 and an untested causal sentence). Numbers come from `results/score_2bc_clean.json` and `results/score_2a_noselect.json`, both scored from the clean worktree (`dirty: false`, git 15dd5f9). `scripts/33_stage2a_select.py` had not finished when this was written; P-S1..S3 are scored in a later addendum.*

**Stage 2B v2** (`results/stage2b_v2_*.json`). V1, V3, V4 (content control) and V5 hold. V2 misses: A1 minus A1b is 9.5e-5, below the 5e-4 threshold. No arm beats the constant forecast; A1 and A1b are significantly worse than C0 (+0.0028 and +0.0027 log loss, 99.17% month-block intervals above 0). The other arms' intervals include 0.

**Stage 2C** (`results/stage2c_*.json`). P-C1 and P-C2 hold. P-C3 misses: plain attention A2 puts mass 0.12 on the last 4 snapshots at every horizon, which is mean pooling. This follows from exchangeable tokens, not from SNR (AMENDMENT 19b). The exploratory arm A2P (adds a position input) moves its last-4 mass from 0.89 at h = 16 to 0.12 at h = 8192; this is descriptive, outside P-C1..P-C3, and does not by itself say why the mass moves.

**Stage 2A** (6 encoder-dataset cells, 10 seeds, `results/score_2a_noselect.json`). All four predictions miss.
- P-A1 misses (3 of 6 cells where the M1 minus M2 interval includes 0 or is negative; 4 needed). At q = 0, k = 0 the gap favours attention in all 6 cells but is significant (interval above 0) in only 3: E1|tfn +0.063, E2|tfn +0.067, E2|sst2 +0.045.
- P-A2 misses (0 of 6). At q = 0 the gap at k = 64 is lower than at k = 0 in every cell; the dilution contrast is significantly negative in 4 of 6 cells (E1|fpb, E1|tfn, E2|tfn, E2|sst2). At k = 64, attention is significantly worse than mean pooling in E1|fpb, E1|tfn, E2|tfn and tied in the other 3.
- P-A3 misses (the gap is smaller at q = 0.4 in 2 of 6 cells; its interval includes 0 in 2 of 6).
- P-A4 misses. At q = 0, k = 64, M2's top-token mass is below the permuted-label copy in all 6 cells (0.03 to 0.07 against 0.15 to 0.28).
- Not tested: why attention loses under distractors. A key-value confounding account (`docs/THEORY_NOTES.md`, Proposition 7) is a hypothesis; no experiment here separates it from optimisation difficulty or the sentence-length shift of AMENDMENT 18a. Nothing here supports or refutes "low SNR explains degeneration": attention beat mean pooling in clean text and lost when distractors were added, so only the distractor dial moved the gap, and in the direction opposite to P-A2.

### AMENDMENT 20 (2026-12-17): Conic/$L$-Layer Synthesis & Scoped Stage 4 Queue
After Stage 2A completion (`E2|sst2`, `33_stage2a_select.py`, full `score_2a.json`), `Stage 2D` (using Theorem 5's $\mathrm{dist}(0, \mathcal{P}_{\mathrm{diff}})$ normalized margin), and `JEPA_SVM` (`K-a..K-d`, `J4`, `J5`), exploratory **Stage 4** will test: (4a) whether a 2-layer contextual self-attention head (`Theorem 8 Part 4`) rescues `Stage 2A` `k=64` distractor confounding over matched 1-layer and broadcast controls; (4b) standalone `L=2..4` parity-chain, conservation, and two-timescale local-angle tracking checks (`docs/THEORY_NOTES.md` Sections 11–14, scripts `38..40`). **Kill criterion:** do not transfer depth claims onto financial series (`Stage 2B/2C`) unless Stage 4 rescues `Stage 2A` `k=64` dilution or improves held-out planted margin over matched 1-layer + broadcast controls.


### AMENDMENT 21 (2026-12-17, night): Stage 4 specified; step 4-0 (training-free kNN check) fixed before it is run
*Replaces the unscored queue of AMENDMENT 20, which had no predictions. Nothing in this amendment has been run by me.*

**What I have seen (disclosure).** `docs/HANDOFF_COMBOS.md` records exploratory runs from another session that I did not do and cannot fully audit. They report: (i) a training-free intra-sentence kNN affinity (m = 6, cosine) separating native from foreign tokens at k = 64 with AUC 0.96 (E1|fpb), 0.92 (E1|tfn) and 0.86 (E2|fpb); (ii) an untuned 2-layer self-attention model (SA2) at k = 64 on E1|fpb with log loss 0.354 to 0.359 against 0.3997 for M2 and 0.3278 for M1; (iii) several geometry, sparsity and parity smoke results. The M1 and M2 values it compares with are the test values of `results/score_2a_noselect.json`, so I cannot rule out that those exploratory numbers were read against test sentences. **Consequences:** cells E1|fpb, E1|tfn and E2|fpb are treated as seen at k = 64 and are reported but not counted as confirmatory below. E1|sst2, E2|sst2 and E2|tfn are the confirmatory cells; as far as the handoff says, no kNN or SA2 number was produced for them. The scripts `38` to `40` are untracked, I have not read them, and nothing from them enters a claim until I have.

**Step 4-0: can distractors be recognised without labels? (training-free, dev split only, no test sentence is read.)**
Setup. For each of the 6 encoder-dataset cells, take the dev split at q = 0, k = 64 exactly as built by `scripts/32_stage2a_train.py` (same distractor seed rule, train-token standardisation). For every token of a diluted sentence compute its affinity: the mean cosine to its m = 6 nearest other tokens in that same diluted sentence. Native tokens are the sentence's own tokens, foreign the 64 distractors. Per sentence compute the AUC of affinity for native versus foreign; the cell score is the mean over dev sentences, with a 99% bootstrap interval over sentences. The control E0 (static embeddings, no context) is run at the same settings.
Caveat fixed in advance: native tokens share one sentence and foreign tokens come from 64 different ones, so some separation is expected from geometry alone. A high AUC shows only that the distractors are recognisable from unlabeled context; it does not show that a trained attention model can use that.
Predictions (probability in brackets).
- P-K1. Mean AUC for E1 and E2 is at least 0.80 in every one of the 6 cells [70%].
- P-K2. E0 AUC is lower than E1 AUC by at least 0.10 in at least 2 of 3 datasets [60%]. If not, contextualisation is not the source of the separation.
- P-K3 (label-free gate, dev only). Keep, in each diluted sentence, the 32 tokens with the highest affinity (the native count is at most 32), and fit M1 (the grid of AMENDMENT 18, same seeds and early stopping) on the kept tokens. In at least 4 of 6 cells the dev log loss of gated M1 at k = 64 is within 0.02 of ungated M1 at k = 0 [50%].
Kill and limits. If P-K1 fails in at least 3 cells, the kNN coherence idea is dropped and not carried into 4a. P-K1..P-K3 are scored on dev and reported with every cell, misses included. No test sentence is scored in 4-0.

**Step 4a (specified, not run; starts only after 4-0 is scored and recorded).** Question: does a 2-layer contextual self-attention head (SA2) recover what 1-layer attention (M2) loses at k = 64? Arms: M1, M2, SA2 (rank-32 factored second layer, residual), and a broadcast 2-layer control with the same parameter count; equal tuning (6 configurations per arm, 3 seeds, early stopping as in AMENDMENT 18); dev only for tuning; test scored once with 10 refit seeds on the three confirmatory cells at q = 0, k = 64 and k = 0. Predictions: P-4a1: SA2 beats M2 at k = 64 with the interval of the log-loss gap above 0 in at least 2 of 3 confirmatory cells [55%]. P-4a2: SA2 is within 0.02 of M1 or better at k = 64 in at least 2 of 3 [40%]. P-4a3: SA2 at k = 0 is not worse than M2 by more than 0.02 in at least 2 of 3 [60%]. Kill: if P-4a1 fails, depth rescue is dropped. The kill rule of AMENDMENT 20 stands: no depth claim is moved to Stage 2B or 2C unless 4a succeeds and a matched broadcast control does not.

**Step 4b (synthetic, exploratory).** Checks of `docs/THEORY_NOTES.md` Sections 11 to 14 by scripts `38` to `40` are run as verification only, with their own pre-registration written before any rerun; they carry no claim in the README until then.

**Not covered.** Fine-tuned encoders, trading claims, and any statement about why attention loses under distractors beyond what 4-0 and 4a show.

### RESULTS 8 (2026-12-17): Stage 4-0, training-free kNN native-versus-foreign check (AMENDMENT 21; dev split only)
`results/stage4_knn_dev.json`, clean manifest (git 9957946, `dirty: false`). One E1|fpb smoke run (AUC 0.966) was seen before the scored run; the scored run repeats it exactly. The first scored run had a dirty manifest because its log sat inside the worktree; it was rerun with the log outside, with identical numbers.
- **P-K1 holds (6 of 6).** Mean AUC: E1 0.907 (SST-2), 0.966 (FPB), 0.919 (TFN); E2 0.916, 0.865, 0.849. The lowest is E2|tfn 0.849, above the 0.80 line.
- **P-K2 holds (3 of 3 datasets).** E0 (static embeddings) AUC is 0.502, 0.541 and 0.511, at least 0.37 below E1. Contextualised tokens are what make distractors recognisable.
- **P-K3 misses (2 of 6; 4 needed).** Gating to the 32 highest-affinity tokens lowers M1's dev log loss at k = 64 in every cell, but the gated model is within 0.02 of ungated M1 at k = 0 only for E1|fpb (+0.014) and E1|tfn (+0.019). The shortfall is +0.154 (E1|sst2), +0.148 (E2|sst2), +0.091 (E2|fpb) and +0.054 (E2|tfn). Part of this is that gating removes native tokens as well when a sentence is shorter than 32; I did not test that.
- Reading: distractors are identifiable without labels in these cells (the separation is partly built in, as stated in AMENDMENT 21), but a top-32 affinity gate does not recover clean-level performance. The kill rule for the kNN idea (P-K1 failing in 3 cells) is not triggered, so 4a may proceed. Nothing here says a trained attention model can use this signal.

### RESULTS 9 (2026-12-19): Stage 4a held-out comparison (AMENDMENT 21)

The registered scorecard is `random stuff/sol-sprint/readout/stage4a-test-score.json`, from clean source commit `1d7e4a4`. The three confirmatory cells were scored once with ten refit seeds per arm. Positive comparator-minus-SA2 log-loss gaps favor SA2; intervals below are the registered 99% sentence-bootstrap intervals.

| Encoder and dataset | Distractors | M1 − SA2 | M2 − SA2 | Broadcast − SA2 |
| --- | ---: | ---: | ---: | ---: |
| MiniLM · SST-2 | 0 | -0.023 [-0.052, +0.005] | -0.043 [-0.066, -0.020] | -0.021 [-0.039, -0.005] |
| FinBERT · SST-2 | 0 | +0.021 [-0.007, +0.047] | -0.024 [-0.044, -0.005] | +0.002 [-0.010, +0.013] |
| FinBERT · Twitter Finance | 0 | +0.036 [+0.008, +0.064] | -0.031 [-0.053, -0.008] | +0.029 [+0.003, +0.055] |
| MiniLM · SST-2 | 64 | +0.010 [+0.001, +0.019] | +0.012 [-0.001, +0.024] | -0.011 [-0.025, +0.005] |
| FinBERT · SST-2 | 64 | +0.018 [-0.010, +0.045] | +0.012 [-0.016, +0.038] | +0.002 [-0.027, +0.031] |
| FinBERT · Twitter Finance | 64 | -0.001 [-0.012, +0.009] | +0.033 [+0.011, +0.054] | -0.007 [-0.029, +0.016] |

- **P-4a1 missed (1/3; two required):** SA2 beat M2 with the sentence interval above zero only in FinBERT/Twitter Finance at k=64. The registered kill rule fires; close the depth-rescue direction and do not transfer that claim to Stage 2B/C.
- **P-4a2 held (3/3):** SA2's mean loss at k=64 was within 0.02 of M1 or better in all three cells.
- **P-4a3 missed (0/3; two required):** at k=0, M2's mean loss was more than 0.02 below SA2 in all three cells; all three intervals are below zero.
- Broadcast-minus-SA2 means at k=64 were within ±0.02, but every interval crossed zero and was wide. This is inconclusive about equivalence and does not show a unique pairwise-context benefit.

The development diagnostic reports means over **three** trained seeds per cell, not one. Its aggregator's manifest records the seed-zero run as its aggregation key; the diagnostic scorer separately verifies and averages all three seeds. This corrects the descriptive wording in the earlier status notes; it does not alter the registered prediction or held-out score.

### RESULTS 10 (2026-12-19): Stage 2A selectability score (AMENDMENTS 18 and 18a)

The archived score is [`score-select.json`](random%20stuff/sol-sprint/sol-4586196/runs/score-select.json), produced by score job 4615976 from the Stage 2A shards. All six E1/E2 dataset settings and the three E0 static controls contain 1,000 samples per dataset and report zero LP errors. The score uses 100 batches per condition, as clarified in AMENDMENT 18a; E2 at $n_b=384$ remains exploratory. The scorer manifest records `dirty: true` and source SHA `341fa32`, so this archival result should be treated as a recorded run with that provenance limitation, not as a clean-tree rerun. On 2026-12-19, `scripts/44_score_selectability.py` recomputed the archived score from all nine saved shard files and exactly reproduced every metric and verdict; this checks the scoring pipeline, not the underlying LP samples. The local checkout has no Stage 2A embedding cache or raw inputs, so a fresh LP run was not possible locally.

| Encoder · dataset | Nearest $n_b$ | Real | G-iso | G-cov | Permuted labels | Real − G-iso | Covariance recovery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 · SST-2 | 128 | 1.00 | 0.95 | 0.91 | 1.00 | 0.05 | -0.80 |
| E1 · FPB | 128 | 1.00 | 0.52 | 0.48 | 1.00 | 0.48 | -0.08 |
| E1 · TFN | 128 | 1.00 | 0.95 | 0.90 | 1.00 | 0.05 | -1.00 |
| E2 · SST-2 | 256 | 1.00 | 0.98 | 1.00 | 1.00 | 0.02 | 1.00 |
| E2 · FPB | 256 | 1.00 | 0.45 | 0.52 | 1.00 | 0.55 | 0.13 |
| E2 · TFN | 256 | 1.00 | 0.98 | 0.99 | 1.00 | 0.02 | 0.50 |

- **P-S1 missed (2/6 settings; 6 required).** Only the two FPB settings exceed the registered 0.10 real-minus-G-iso threshold. The auxiliary E0 static-less-than-E1 comparison holds in all three datasets.
- **P-S2 missed (1/6; 6 required).** Only E2/SST-2 reaches the 0.70 covariance-recovery threshold. Covariance matching does not consistently account for the real-token excess.
- **P-S3 missed (3/6; 6 required).** E1's permuted-label feasibility differs from real by 0.28, 0.30, and 0.75 at $n_b=256$ for SST-2, FPB, and TFN, respectively. E2 meets the 0.05 bound at all primary batch sizes. The E2/FPB difference of 1.00 at $n_b=384$ is exploratory and excluded from this verdict.
- Interpretation: the strong excess over G-iso is concentrated in FPB; SST-2 and TFN show little or no excess near the selected transition sizes. E1's large-batch label sensitivity also contradicts a geometry-only account in those three settings. These are threshold outcomes from 100 batches, not a causal decomposition; the small batch count and dirty source manifest limit precision and reproducibility. A focused follow-up should first validate E1's $n_b=256$ permutation effect and FPB's unusually large real-versus-Gaussian gap before proposing a broader mechanism or Stage 2D transfer.

### AMENDMENT 22 (2026-12-19): why does one-layer attention lose under distractors? A selection-set theory and a dev-only diagnostic (written before any code for it)
**Observed (RESULTS 7).** In Stage 2A at k = 64 distractors, attention (M2) is significantly worse than mean pooling (M1) on the small datasets (log-loss gap M1 minus M2 of -0.072 on E1|fpb, -0.049 on E1|tfn, -0.034 on E2|tfn) and ties on SST-2 (-0.002 and +0.006), whose training set is 6 to 14 times larger. M2's top-token attention mass at k = 64 is 0.03 to 0.07, below the permuted-label copy (0.15 to 0.28). The dataset-size pattern was noticed while writing this amendment, after RESULTS 7, so it is a post-hoc observation, and the predictions below are what tests it.

**Candidate explanations (none is shown; AMENDMENT 21 and RESULTS 9 say nothing about why).**
- **H-conf (key-value confounding, THEORY_NOTES Proposition 7).** Pool distractors carry sentiment from other sentences, so attention-weighted values are biased by foreign sentiment. This is a bias effect and needs sentiment-bearing distractors.
- **H-sel (selection-set contamination, new, heuristic).** Let token scores be $s_t = w^\top x_t$. A native token of a sentence with label $y$ has $y\,s_t \sim \mu + \sigma g$ and a foreign token has $y\,s_t \sim \sigma g'$ with zero mean, because the foreign host label is independent of $y$. The max over $k$ foreign tokens is about $\sigma\sqrt{2\ln k}$, which exceeds the native margin $\mu$ once $k \gtrsim \exp(\mu^2/2\sigma^2)$. The label-conditioned Att-SVM target $\mathrm{opt}_i = \arg\max_t y_i s_t$ is then foreign with probability about $k/(k+n_i)$ or more, so empirical risk minimisation can fit the training labels by choosing, for each training sentence, whichever of the $k$ random tokens agrees with its label. That fit does not carry to new sentences, whose distractors are different. The prediction is a variance (selection-complexity) effect that does not need sentiment in the distractors and shrinks with training size: roughly an excess risk of order $\sqrt{d\ln(n_i + k)/N_{\mathrm{train}}}$, where $N_{\mathrm{train}}$ is the number of training sentences. This is a heuristic with a stated order-statistics step; it is not a theorem, and I have not searched the literature on attention under distractors beyond what is cited in `docs/PRIOR_ART.md`.
- **H-opt (optimisation lock-in).** With $p = 0$ at the start and weak gradient from diluted signal, M2 stays near mean pooling. This predicts M2 close to M1, which does not match a gap of -0.07, so I give it little weight, but the diagnostic cannot rule it out.

**Diagnostic (dev split only, no test sentence is read; M1 and M2 only; grid, seeds and early stopping as in AMENDMENT 18, equal for both arms; log loss on dev with 99% bootstrap intervals over dev sentences; q = 0).** Gap = dev log loss of M1 minus M2, positive means attention better. Arms are tuned on the same dev set they are scored on, equally for both, so absolute levels are optimistic and the comparisons between conditions are the object.
- **D1 (distractor type).** At k = 64, in all 6 encoder-dataset cells: pool distractors (as in 2A), neutral Gaussian distractors with the covariance of the train tokens (G-cov; no sentiment, no sentence structure), and k = 0 (oracle removal).
- **D2 (training size).** On SST-2 (E1 and E2), subsample the training set to 1,180 and 2,692 sentences (the FPB and TFN sizes) at k = 64 pool; the 16,000 point is the existing dev result of `results/stage2a_dev_sst2_E{1,2}.json` (git 15dd5f9).
- **D3 (dose).** On E1 and E2 with FPB and TFN, k in {0, 4, 16, 64, 128} with pool distractors.
- **D4 (training-free).** Per cell at k = 64, the fraction of train sentences whose Att-SVM target $\mathrm{opt}_i$ (direction $w$ as in AMENDMENT 18a) is a foreign token, for pool and G-cov distractors.

**Predictions, set now (probability in brackets).**
- P-X1 (G-cov versus pool). H-sel predicts the gap under G-cov distractors is within 0.03 of the gap under pool distractors in at least 4 of 6 cells [45%]. H-conf predicts it exceeds the pool gap by more than 0.03 (attention hurt less when distractors carry no sentiment) in at least 4 of 6 cells [30%]. The two are not exhaustive; if neither holds, neither is supported.
- P-X2 (training size). The SST-2 gap at k = 64 with 1,180 training sentences is lower than at 16,000 by at least 0.03 for both encoders [60%].
- P-X3 (dose). The gap is non-increasing in k (differences up to 0.01 ignored) in at least 3 of the 4 cells [70%].
- P-X4 (targets). The foreign fraction of Att-SVM targets at k = 64 is at least 0.5 in every cell, for both pool and G-cov [70%].
- P-X5 (replication). M1 beats M2 on dev at k = 64 with pool distractors, with the 99% interval above 0, in at least 3 of 6 cells [65%]. If this fails, the dev split does not reproduce the test finding and D1 to D3 are not interpreted.

**What each outcome means.** If P-X1 H-sel holds and P-X2 holds, the selection-set account is supported and confounding is not needed to explain the loss. If P-X1 H-conf holds and P-X2 fails, confounding is supported. If neither pair holds, I report the pattern as unexplained. Any mechanism claim would then be confirmed once on the three confirmatory cells' test split under a new amendment; this amendment does not score test.

**Not covered.** Fine-tuned encoders, multi-head attention, any link to financial series (Stage 2B and 2C have no distractor construction), and a proof of H-sel.

### AMENDMENT 22a (2026-12-19, before any scored run of the AMENDMENT 22 diagnostic): cost-driven design change and what was seen
**Seen.** A smoke run of `scripts/46_stage4_diagnose.py` (one job, E1|fpb at k = 64 with G-cov distractors; grid cut to one configuration, 3 epochs; not scored) printed a dev gap M1 minus M2 of +0.13 (attention better), which is a 3-epoch artefact and is not used, and a foreign-target fraction (D4) of 0.484 for that cell. The D4 value is training-free, so it is the real value for that one cell and is below the 0.5 bound of P-X4; I saw it before the scored run and the prediction is not changed.
**Changes (cost; written before the scored run).** (1) At the full 16,000 training sentences each SST-2 job would take hours, so D1's SST-2 cells (E1 and E2, all three conditions) use a fixed random subsample of 2,692 training sentences (the TFN size), consistently within each cell; D2 then adds the 1,180 point, and the 2,692 point of D2 is the D1 pool condition. The 16,000 reference for P-X2 is the existing dev result from `results/stage2a_dev_sst2_E{1,2}.json`, compared by mean log loss only (no interval). (2) Because SST-2 is no longer in its 2A configuration, P-X5 counts only the four FPB and TFN cells: at least 2 of those 4 [65%]. All other predictions are unchanged, including P-X1 over 6 cells (SST-2 at 2,692) and P-X3 over the 4 dose cells. (3) The scored run is made from a clean worktree; dev-tuning and scoring are the same split, as stated in AMENDMENT 22.

### AMENDMENT 23 (2026-12-19, before any run of the K-checks): implementation details for K-a to K-d and what has been seen
**Seen.** `docs/HANDOFF_COMBOS.md` reports pilot numbers from another session on the same questions (unequal-length 2D off-centre starts: dual loss trapped in 0 of 20 runs, squared loss in 17 of 20; a Face(T = 6, d = 8) instance with cos 0.99 for the dual loss and 0.29 for squared loss). I have not read that session's code and did not reproduce it. The pass criteria of AMENDMENT 7 and 14 are unchanged and the checks here are written independently of that code.
**Details fixed now (no threshold changed).** (1) K-a: instance x = (1, 0), (-0.5, 0.8), (-0.5, -0.8), y = (0.2, 0.1); Newton on $D$ and an independent root finder on $m(p) - y$ must agree to 1e-6 in $p$ and give $\|m(p) - y\| \le 10^{-9}$. (2) K-b: 50 instances (seeds 0 to 49), $T = 6$, $d = 4$, tokens i.i.d. standard normal, $y$ a Dirichlet(1) combination; starts $p = 0$ and a saturated start $p_0 = 6 (x_w - \bar x)/\|x_w - \bar x\|$ with $x_w$ the token farthest from $y$; the pass criterion is relative error $\|p_{GD} - p^*\| / \|p^*\| \le 10^{-6}$ against Newton on $D$. (3) GD is plain gradient descent with a constant step and a fixed budget (200,000 steps for K-b to K-d). The step is chosen per (loss, check, start) from {0.03, 0.1, 0.3, 1, 3, 10} on 10 tuning instances (seeds 100 to 109), by the highest pass count and then the smaller step, and applied unchanged to the 50 scored instances (K-b) or the scored instances below; the same grid is used for $L$ and $D$. (4) K-c: the obtuse instance $x_o = (0, 0.2), x_2 = (10, 0), x_3 = (-1, 0)$ for $n = 1$; 30 random $n = 1$ separable instances ($T = 6$, $d = 4$, $y$ = a random token); and 30 multi-sample planted instances ($n = 20$, $T = 6$, $d = 12$, targets $y_i = x_{i, o_i}$ with $o_i = \arg\max_t x_{it}^\top p^\star$ for a random $p^\star$, so the Att-SVM is feasible). Pass is $\cos(p_{GD}, p_{SVM}) \ge 0.95$ at the final step, per instance, summarised as pass counts for $D$ and $L$; the Att-SVM comes from SLSQP on the primal QP. A "trap" is a final state in which the largest attention weight is not on the target token. (5) K-d: $T = 5$, $d = 8$ (a simplex, so every subset of tokens is a face), 30 instances per target $(1/2, 1/2)$ and $(1/3, 2/3)$ on a random pair, thresholds of AMENDMENT 14. (6) Scored from a clean worktree with a manifest; J4 and J5 are not run here. Misses are reported; K-b, K-c and K-d outcomes drop the corresponding conjecture as AMENDMENT 7 states.

### RESULTS 11 (2026-12-19): JEPA-SVM known-answer checks K-a to K-d (AMENDMENTS 7, 14, 23)
`results/stage4_jepa_k.json`, clean manifest (git e9e2353, `dirty: false`, 21 min). A 2,000-step smoke run of the same script was seen before the scored run (squared loss trapped on the obtuse instance and at off-centre starts, dual loss not); the scored run uses the registered 200,000 steps. The scored result is not blind to that smoke run. Synthetic Gaussian tokens, noiseless targets, plain gradient descent with a step chosen on 10 tuning instances per (loss, check, start).
- **K-a passes.** Newton on $D$ and an independent root finder agree on $p$ to 1e-6 and $m(p) = y$ to 1e-9.
- **K-b (interior target), strict reading fails for both losses; the loss comparison is the finding.** Instances (of 50) within relative error 1e-6 of the moment-matching point: $D$ 48 from $p = 0$ and 48 from the saturated start; $L$ 29 and 26. The registered text says "over 50 random instances" without a count, so I report counts and not a verdict on the exact threshold. The two $D$ misses (instances 3 and 37) have $\|p^*\|$ of 14.6 and 26.9 against a median of 1.8: the target is near the hull boundary and convergence is slow in the budget (relative errors 1.6e-5 and 1.5e-3); this check was made after the result and is post hoc. The $L$ misses were not diagnosed. The prediction of AMENDMENT 13a (GD on $L$ stalls where $D$ converges) is supported in direction.
- **K-c (vertex target).** Random $n = 1$ instances with cos to Att-SVM at least 0.95: $D$ 30 of 30 from both starts; $L$ 28 of 30 from $p = 0$ and **14 of 30 from the saturated off-centre start**, where $L$ ends on a wrong token in 23% of runs and $D$ in 0%. Multi-sample ($n = 20$): 30 of 30 for both losses from both starts. Obtuse instance ($x_o = (0, 0.2), x_2 = (10, 0), x_3 = (-1, 0)$, start $p = 0$): $D$ reaches cos above 0.999 at every step size; $L$ reaches 0.999 at step sizes 0.03 and 0.1 and ends on the wrong token (cos 0.008) at step sizes 0.3 and above. Under the AMENDMENT 7 kill rule, the squared-loss vertex claim is not supported from off-centre starts (14 of 30) and survives only from $p = 0$, in the multi-sample case and at small step sizes; the dual-loss claim holds in all cases tried.
- **K-d (face target).** Minimal-face LP identifies the face in 30 of 30 instances. Instances (of 30) meeting both cos at least 0.95 to the face-SVM and in-face weight error at most 0.02: $D$ 30 (target 1/2, 1/2) and 30 (1/3, 2/3); $L$ 25 and 27.
- **Reading and limits.** The dual (log-partition) loss reproduced every predicted limit object it was tested on; the squared loss reproduced most of them from $p = 0$ but was less reliable, and from a saturated start near a wrong token it was trapped in 23% of runs. This is consistent with the Fisher-preconditioning identity $\nabla L = \Sigma_p \nabla D$, but I did not test that the preconditioner is the cause. These are synthetic checks with a fixed-value attention predictor and exact targets; J4 and J5 (noisy planted targets, learned value projection) have not been run, and nothing here is a statement about JEPA models with learned encoders. A literature search for novelty (Thrampoulidis 2402.18551 is the closest known work) has not been done.
- **Worktree note.** The worktree HEAD was moved to e9e2353 while the AMENDMENT 22 diagnostic was running; the two result files are excluded in the local git exclude so neither manifest is marked dirty by the other.

### RESULTS 12 (2026-12-19): AMENDMENT 22 diagnostic, why attention loses under distractors (dev split only; `results/stage4_diagnose_dev.json`, git e9e2353, dirty = false, 32 jobs, about 5.3 hours)
Gap = dev log loss of M1 minus M2; negative means attention is worse. 99% bootstrap intervals over dev sentences. Arms are tuned and scored on the same dev set, so levels are optimistic and the comparisons between conditions are the object. SST-2 cells use the 2,692-sentence training subsample of AMENDMENT 22a.

| Cell | k=0 | pool k=64 | G-cov k=64 | foreign frac pool / G-cov |
|---|---|---|---|---|
| E1 sst2 | -0.001 | -0.0385 [-0.049, -0.027] | +0.034 [0.012, 0.056] | 0.78 / 0.71 |
| E2 sst2 | +0.009 | +0.003 [-0.008, 0.014] | +0.033 [0.016, 0.050] | 0.83 / 0.86 |
| E1 fpb | +0.093 | -0.115 [-0.163, -0.066] | +0.038 [-0.055, 0.115] | 0.61 / 0.48 |
| E2 fpb | -0.002 | +0.004 [-0.035, 0.043] | +0.027 [-0.018, 0.070] | 0.60 / 0.60 |
| E1 tfn | +0.064 | -0.063 [-0.096, -0.029] | +0.046 [-0.016, 0.098] | 0.64 / 0.50 |
| E2 tfn | +0.042 | -0.004 [-0.031, 0.022] | +0.032 [-0.023, 0.077] | 0.65 / 0.65 |

**Scored against AMENDMENT 22 and 22a.**
- **P-X1 (G-cov versus pool).** The H-sel prediction (G-cov gap within 0.03 of the pool gap in at least 4 of 6 cells) **missed**: 1 of 6 (E2|fpb, difference 0.023; E2|sst2 misses by 0.0004, at 0.0304). The H-conf prediction (G-cov gap exceeds the pool gap by more than 0.03 in at least 4 of 6) **held**: 5 of 6 (E1|sst2 0.073, E1|fpb 0.152, E1|tfn 0.109, E2|sst2 0.0304, E2|tfn 0.035).
- **P-X2 (training size).** **Missed**: 1 of 2 encoders. The SST-2 gap at 1,180 training sentences is lower than the 16,000 reference by 0.051 for E1 (-0.054 versus -0.003) but by 0.021 for E2 (-0.018 versus +0.003). The 16,000 reference is the existing 2A dev result (3 seeds, its own configuration; mean log loss, no interval), so the comparison is not like for like. Within this run the attention penalty also shrinks with training size for both encoders (gap at 1,180 and 2,692 sentences: E1 -0.054, -0.039; E2 -0.018, +0.003).
- **P-X3 (dose).** **Missed**: 2 of 4 cells non-increasing in k, tolerance 0.01. E1|fpb holds (largest rise 0.008), E2|tfn holds (0.003), E1|tfn fails by 0.001 (rise 0.0110 from k=64 to 128), E2|fpb fails (rise 0.032 from k=4 to 16, within noise). The two E1 cells fall steeply with k (fpb +0.093 at k=0 to -0.107 at k=128; tfn +0.064 to -0.052); the E2 cells are flat within their intervals.
- **P-X4 (foreign targets).** **Missed**: minimum 0.484 (E1|fpb, G-cov), the one value seen before the scored run (AMENDMENT 22a). Pool values are all 0.60 or above; the other G-cov values are 0.50 or above.
- **P-X5 (replication).** **Held at the threshold**: pool k=64 interval wholly below 0 in 2 of 4 FPB/TFN cells (E1|fpb, E1|tfn); E2|fpb and E2|tfn are null. E1|sst2 is also significant (-0.039) but is outside the registered count. So the dev split reproduces the test finding for E1 and not for E2.

**Reading under the AMENDMENT 22 decision rule.** The rule pairs P-X1 H-sel with P-X2 for H-sel, and P-X1 H-conf with a failed P-X2 for H-conf. P-X1 supports H-conf and rejects H-sel; P-X2 failed, so the pair "H-conf holds and P-X2 fails" is satisfied formally. I do not treat this as confirmation, for these reasons.
- G-cov distractors are drawn from a Gaussian with the train-token covariance, so they are distributionally separable from real tokens. Attention could learn to ignore them by distribution, with no sentiment involved, so a better gap under G-cov is also what a "foreign tokens are easy to filter when they look foreign" account predicts. P-X1 cannot separate sentiment bias from separability. A control with sentiment-free but in-distribution distractors (for example, real tokens with sentiment-orthogonalised values) was not run.
- Attention is not worse than mean pooling with neutral distractors: it is better by 0.027 to 0.046 in all six cells, though only two intervals (SST-2) exclude 0. So the loss to M1 is specific to pooled in-distribution distractors, in E1, and on small training sets. That is a descriptive result, not a mechanism.
- The effect is E1-specific. E2 shows no significant loss in any FPB/TFN cell, as in RESULTS 7 for FPB.
- H-opt was not tested directly. The M1 and M2 configurations chosen differ by cell (learning rates 0.001 to 0.01), so optimisation settings are not held fixed across conditions.
- The foreign fraction is high (0.5 to 0.86) in nearly every cell, including E2 cells where attention does not lose, so the foreign fraction of the Att-SVM target does not predict the gap. This is evidence against H-sel as stated, not a refutation of a version with another mechanism.

**Disclosures.** The worktree HEAD moved from 2f4a70a to e9e2353 during the run (script 46 identical between them; the manifest records e9e2353). The two result files are in the local git exclude (`.git/info/exclude`), so this file was added with `git add -f`. The Stage 2A selectability run of this session (processes started 2026-12-17 17:33, no progress output) was stopped by me on 2026-12-19 after about 2 days 20 hours with no result file written; the 2A selectability evidence is RESULTS 10 only (dirty manifest). Test sentences were not read. Nothing here is confirmed on the test split.

### AMENDMENT 24 (2026-12-20, before any code or run for it): which property of pool distractors makes attention lose to mean pooling? A decoupling control for RESULTS 12
**Why.** RESULTS 12 found that attention (M2) beats mean pooling (M1) with Gaussian distractors of matched covariance (G-cov) but loses to it with pool distractors in E1 cells. G-cov differs from pool in several ways at once: it has no sentiment, but it is also distributionally separable from real tokens, has Gaussian (not bimodal) coordinates along the sentiment direction, and has no coupling between that direction and the rest of the token. P-X1 therefore cannot separate sentiment bias from separability or from the shape of the marginal. This amendment registers two in-distribution controls that each remove one property. It does not test H-opt. It is dev-only and exploratory.

**Setup (all in the standardised token space used by script 46).** Let $w$ be the unit ridge direction fitted on the mean of the native tokens of the train sentences against the train labels (the same $w$ as the D4 diagnostic; no dev label is used). For each distractor token $x$ drawn from the split's own pool:
- **ORTH:** $x' = x - (x^\top w)\,w$. The sentiment direction is removed; everything else about the token is kept.
- **SHUFW:** $x' = x - (x^\top w)\,w + s\,w$, where $s = x_2^\top w$ for a second pool token $x_2$ drawn independently. The marginal distribution of the $w$-coordinate over distractors is exactly the pool's (same bimodality and tails), but it is decoupled from the token's other coordinates.

Both conditions use k = 64, M1 and M2 only, the grid, seeds, early stopping and equal tuning effort of AMENDMENT 18 and script 46, log loss on dev, gap = M1 minus M2, and 99% bootstrap intervals over dev sentences, as in AMENDMENT 22. Cells: E1 and E2 on FPB and TFN (4 cells) and E1 on SST-2 with the 2,692-sentence subsample of AMENDMENT 22a (1 cell): 5 cells × 2 conditions = 10 jobs. The reference gaps for pool and G-cov at k = 64 are the existing RESULTS 12 values (same dev sets, same seeds); they are not rerun. A new script, `scripts/48_stage4_decouple.py`, will import the script 46 machinery unchanged and write `results/stage4_decouple_dev.json`; it will be run from a clean worktree.

**Notation.** $\Delta_c$ = gap under condition $c$ minus the RESULTS 12 pool gap in the same cell (positive: attention recovers). The three "E1 cells" are E1|fpb, E1|tfn and E1|sst2, where the pool gap is significantly negative. The two "E2 cells" are E2|fpb and E2|tfn, where the pool gap is about 0.

**Predictions, set now (probability in brackets).**
- **P-Y1 (removing the sentiment direction helps).** $\Delta_{\mathrm{ORTH}} > 0.03$ in at least 2 of the 3 E1 cells [60%].
- **P-Y2 (marginal versus coupling).** Two exclusive readings, scored on SHUFW in the 3 E1 cells.
  - Marginal: $|\Delta_{\mathrm{SHUFW}}| \le 0.03$ in at least 2 of 3, so the shape of the pool marginal along $w$ alone reproduces the loss [30%].
  - Coupling: $\Delta_{\mathrm{SHUFW}} > 0.03$ in at least 2 of 3, so the loss needs the sentiment coordinate to be tied to the token's other structure [40%].
  - If neither holds, I report it as unresolved.
- **P-Y3 (E2 sanity).** Both $|\Delta_{\mathrm{ORTH}}|$ and $|\Delta_{\mathrm{SHUFW}}|$ are at most 0.03 in at least 3 of the 4 comparisons over the 2 E2 cells [55%].
- **Reported, not predicted.** The share of pool-token variance along $w$; the D4 foreign-target fraction under ORTH and SHUFW; and the M2 chosen configurations per cell.

**What each outcome means.**
- P-Y1 holds and P-Y2 coupling holds: the loss needs sentiment-carrying structure in the distractors, consistent with key-value confounding (H-conf), and it is not a marginal-tail effect (H-sel as stated).
- P-Y1 holds and P-Y2 marginal holds: the loss is carried by the $w$-marginal alone, which is closer to H-sel with a non-Gaussian marginal, and G-cov was too benign because it is Gaussian.
- P-Y1 fails: the loss does not come from the sentiment direction, and separability or other in-distribution geometry is the live explanation; neither H-conf nor H-sel is supported.
- Whatever the outcome, a mechanism claim needs one confirmation on the test split of the confirmatory cells of AMENDMENT 21 (E1|sst2, E2|sst2, E2|tfn) under a further amendment. Note that those cells are not the ones with the largest effect (E1|fpb and E1|tfn are non-confirmatory), which limits what can be confirmed.

**Limits.** A single linear direction $w$ is removed or decoupled; sentiment may be carried by other directions, so ORTH is a partial control. Dev tuning and dev scoring use the same split (equal for both arms), so levels are optimistic. The reference gaps come from a different run (RESULTS 12, git e9e2353), so a small difference between runs cannot be excluded beyond the shared seeds. Run time is not timed; my guess is about 2 hours on 3 workers, dominated by the two SST-2 jobs, and I have not measured it. Nothing from the test split is read.

### AMENDMENT 25 (2026-12-20, before any code or run for it): can the squared-loss trap of RESULTS 11 be removed by changing the optimiser or the preconditioner? (Stage 4 JEPA-SVM, step 1)
**Why.** RESULTS 11 found that gradient descent on the dual loss $D$ reproduced every predicted limit object, while on the squared loss $L$ it trapped on a wrong token in 23% of off-centre K-c runs (14 of 30 passed) and on the obtuse instance at step sizes of 0.3 and above. The Fisher identity $\nabla L = \Sigma_p \nabla D$ (with $\Sigma_p$ the covariance of the tokens under the softmax weights) predicts that the trap is a vanishing-preconditioner effect: near a saturated wrong vertex $\Sigma_p$ is exponentially small, so $L$ stalls while $\nabla D = m(p) - y$ stays order one. This amendment tests whether two practical changes remove the trap on the same instances. The headline would be practical only if one of them does.

**Seen.** `docs/HANDOFF_COMBOS.md` contains pilot numbers from another session (see AMENDMENT 23); I have not read its code. I have not run Adam or any natural-gradient step on these instances. I know from the algebra that in the K-checks the keys equal the values, so $\nabla D = m(p) - y$ exactly and a natural step with $\Sigma_p^{-1}$ on $L$ is $D$ up to damping. So the natural-gradient arm below is a numerical check of the identity and of how much damping the identity tolerates, not a new method. The practical question is the case where values differ from keys (J5), which this amendment does not cover.

**Arms (K-b, K-c and K-d instances, seeds, starts, step budget 200,000, pass criteria and thresholds exactly as in AMENDMENT 23 and RESULTS 11; nothing about the scoring changes).**
- **L** and **D**: plain gradient descent as in RESULTS 11, rerun here with the wider grid below so that every arm has the same tuning effort (24 configurations).
- **A-L (Adam on $L$):** Adam with the usual defaults ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$).
- **N-L (damped natural step on $L$):** $p \leftarrow p - \eta\,(\Sigma_p + \lambda I)^{-1} \nabla L$.

**Tuning (10 tuning instances, seeds 100 to 109, as in AMENDMENT 23; pick the highest pass count, then the smaller step).**
- L and D: 24 log-spaced step sizes in [0.01, 30].
- A-L: 24 log-spaced step sizes in [0.001, 3].
- N-L: 6 step sizes {0.1, 0.3, 1, 3, 10, 30} times 4 damping values $\lambda \in \{10^{-2}, 10^{-4}, 10^{-6}, 10^{-8}\}$.
The configuration is chosen per (arm, check, start) and applied unchanged to the scored instances. For N-L the chosen $\lambda$ is reported, and the pass count at each fixed $\lambda$ (with its best step size on the tuning instances) is also reported.

**Script and files.** `scripts/49_jepa_fixes.py` (new, written after this amendment) writes `results/stage4_jepa_fix.json`; run from a clean worktree; `results/stage4_jepa_k.json` is the reference for RESULTS 11. The wall time is estimated at 30 to 60 minutes from a measured 58 microseconds per step at 50 instances and 135 microseconds at 240 (plain numpy, one process); the tuning grids are stacked into one batch per (arm, check, start), and independent units run on 3 worker processes. Partial results are written to `results/logs/` after every unit and the run can resume from them. (Pre-run edit, 2026-12-20, made before any code existed.)

**Predictions, set now (probability in brackets). Primary quantity: K-c, $n = 1$, off-centre start, instances passing out of 30 (RESULTS 11: $D$ 30, $L$ 14).**
- **P-F1 (Adam).** A-L passes at least 22 of 30 [50%] and at most 29 of 30 [65%], that is, it reduces the trap but does not match $D$.
- **P-F2 (natural step).** N-L at its tuned configuration passes at least 29 of 30 [55%]. With $\lambda = 10^{-2}$ fixed, N-L passes at most 20 of 30 [60%], because damping above the size of $\Sigma_p$ near saturation leaves the step nearly proportional to $\nabla L$ again.
- **P-F3 (ranking).** On this quantity, $D \ge$ N-L $\ge$ A-L $>$ $L$ in pass counts, ties allowed [45%].
- **P-F4 (interior target, K-b from the off-centre start, of 50).** N-L passes at least 45 [50%]; A-L passes at least 36 [50%] (RESULTS 11: $L$ 26, $D$ 48).
- **P-F5 (obtuse instance).** N-L reaches cos above 0.999 at every step size in {0.1, 0.3, 1, 3, 10, 30} at its tuned $\lambda$ [50%]; A-L does so at every step size in its own grid [35%].

**Kill rule.** If neither A-L nor N-L passes at least 22 of 30 on the primary quantity, the claim "an optimiser or preconditioner change removes the trap" is dropped, and what remains is the characterisation of the trap itself (RESULTS 11). If $D$ passes fewer than 28 of 30 here, the rerun conflicts with RESULTS 11 and I will report both before reading anything else. If the best arm reaches 29 or more, the practical statement is limited to: for keys equal to values, minimising $D$ (equivalently, the natural step) removes the squared-loss trap on these instances.

**What each outcome means for the project.**
- N-L at 29 or more with A-L below it: the trap is a preconditioner effect, as the identity says, and the next step (J5) asks whether the same holds when values differ from keys, where $D$ is unavailable and the damped step needs the cross-covariance of values and keys.
- A-L at 29 or more: a standard optimiser already removes the trap, the trap is a statement about plain gradient descent, and the practical value is smaller.
- Both fail the kill rule: the trap is not simply a conditioning problem on these instances, and I stop the fix line.

**Limits.** Synthetic Gaussian tokens with keys equal to values and exact noiseless targets (J4 and J5 not run); $d = 4$ for K-b and $d \le 8$ elsewhere, so nothing is shown about large dimension or learned encoders; one family of instances; plain Adam defaults only; and the K-b misses of RESULTS 11 included a slow-convergence effect near the hull boundary that is a budget issue, not a trap. Prior-art status is as in `docs/PRIOR_ART_STAGE4.md`; no novelty claim. Nothing here is a statement about real JEPA training.

**Pre-run clarifications to AMENDMENT 25 (2026-12-20, before any scored run).** (1) For $n > 1$ samples per instance (K-c multi-sample), $\Sigma_p$ in N-L is the average over samples of the per-sample covariance, so N-L equals the dual-loss step only when $n = 1$. (2) Tie rules in tuning: highest tuning pass count, then the smaller step size, then (for N-L) the larger $\lambda$. (3) The N-L "tuned $\lambda$" used for P-F5 is the $\lambda$ chosen for K-c, $n = 1$, off-centre start. (4) The obtuse instance is not tuned: each arm runs at every step size of its own grid (L and D: {0.03, 0.1, 0.3, 1, 3, 10}; A-L: {0.003, 0.01, 0.03, 0.1, 0.3, 1}; N-L: {0.1, 0.3, 1, 3, 10, 30} at each of the four $\lambda$), start $p = 0$, same cos criterion as RESULTS 11. (5) K-d uses the $p = 0$ start only, as in RESULTS 11. (6) Instances, seeds, starts and pass criteria are copied from script 47 without change; `scripts/49_jepa_fixes.py` has a `--selftest` that checks its L and D steps against script 47's to 1e-12 and checks that N-L with tiny $\lambda$ follows the D steps for $n = 1$.

**AMENDMENT 25a (2026-12-20, before the scored run): what was seen and how the script runs.** A smoke run of `scripts/49_jepa_fixes.py` at 2,000 steps (not scored; same code, same instances) was seen before the scored run, so the scored run is not blind to it. It showed, for K-c $n = 1$ from the off-centre start, 5 of 30 passes for $L$, 26 of 30 for $D$, 6 of 30 for Adam and 17 to 26 of 30 for the four N-L damping values at 2,000 steps; these are not budget-converged and I do not use them. The N-L arm is run as four independent units, one per $\lambda$, and the tuned $\lambda$ is chosen afterwards by the registered tie rules; this changes scheduling only. The scored run uses 5 worker processes, writes `results/logs/stage4_jepa_fix.partial.json` after every unit, and can resume from it. The `--selftest` passed (L and D steps match script 47 to 1.1e-16; N-L with $\lambda = 10^{-12}$ and $n = 1$ follows the D steps to 2e-11). The measured serial cost at 2,000 steps is 252 s, so I expect about 25,000 CPU-seconds at 200,000 steps, about 1.5 hours on 5 workers; this is an extrapolation.

### RESULTS 13 (2026-12-20): optimiser and preconditioner fixes for the squared-loss trap (AMENDMENTS 25, 25a; `results/stage4_jepa_fix.json`, git e6f9b6d, dirty = false, 60 units, 4,658 s on 5 workers)
Synthetic Gaussian instances with keys equal to values, exact targets, plain numpy float64, 200,000 steps, 24 tuning configurations per arm (seeds 100 to 109), scoring instances as in RESULTS 11. A 2,000-step smoke run was seen before this run (AMENDMENT 25a). Run from worktree `wt_fix`. N-L uses the damping value chosen on the tuning instances; the four fixed-damping results are reported too.

| K-c, $n = 1$, off-centre start (passes of 30; trap fraction) | pass | trap |
|---|---|---|
| $L$ (RESULTS 11: 14) | 13 | 0.27 |
| $D$ (RESULTS 11: 30) | 29 | 0.00 |
| A-L (Adam on $L$) | 17 | 0.00 |
| N-L, tuned ($\lambda = 10^{-4}$) | 30 | 0.00 |
| N-L, $\lambda = 10^{-2}$ / $10^{-4}$ / $10^{-6}$ / $10^{-8}$ | 26 / 30 / 30 / 30 | 0.03 / 0 / 0 / 0 |

**Scored against AMENDMENT 25.**
- **P-F1 (Adam).** **Missed.** A-L passes 17 of 30, below the registered lower bound of 22; the upper bound of 29 holds. Adam helps only a little (13 to 17) and does not remove the trap in the sense of reaching $D$'s level.
- **P-F2 (natural step).** **Half held.** N-L at its tuned damping passes 30 of 30 (at least 29: held). With $\lambda = 10^{-2}$ it passes 26 of 30, not at most 20 (missed): damping at $10^{-2}$ costs four runs, not a return to the squared-loss level.
- **P-F3 (ranking $D \ge$ N-L $\ge$ A-L $> L$).** **Missed**: N-L (30) is one above $D$ (29); A-L (17) is above $L$ (13).
- **P-F4 (K-b, off-centre start, of 50).** **Half held.** N-L passes 48 (at least 45: held); A-L passes 31 (at least 36: missed). Reference: $L$ 25, $D$ 48. From $p = 0$: $L$ 30, $D$ 48, A-L 26, N-L 48.
- **P-F5 (obtuse instance).** **Mostly missed.** N-L at the damping tuned on K-c ($\lambda = 10^{-4}$) reaches cos above 0.999 at step sizes 0.1, 0.3 and 1 and ends on the wrong token at 3, 10 and 30. A-L reaches cos above 0.999 at every step size of its grid (0.003 to 1; held). $D$ works at every step size from 0.03 to 10, and $L$ traps from 0.3 up, as in RESULTS 11. So the natural step is not step-size robust like $D$ even at the smallest damping tried (at $\lambda = 10^{-8}$ it works up to 3 and fails at 10 and 30).
- **Kill rule.** Not triggered: N-L passes at least 22 of 30 on the primary quantity, and $D$ passes 29, above the 28 floor.

**What the results say.**
- On the primary quantity the natural step with small damping removes the squared-loss trap (13 to 30 of 30), reaching $D$'s level; Adam (a diagonal rescaling) does not (17). This is consistent with the Fisher-preconditioner reading of RESULTS 11, which the identity predicts, but I did not run an intervention that isolates the cause beyond this comparison. In these checks (keys equal values, $n = 1$) the natural step is the dual-loss step up to damping, so it shows the identity at work, not a new method.
- The trap is specific to this regime. For the multi-sample case ($n = 20$), every arm passes 30 of 30 from both starts, including plain $L$, so a trap needs the single-sample saturated geometry. For K-d (face targets) $L$ passes 27 and 28 of 30, A-L only 11 and 10, and $D$ and N-L 30.
- Adam is worse than $L$ on K-d (11 and 10 against 27 and 28) and on K-b from $p = 0$ (26 against 30), so it is not a safe default here.
- The N-L damping matters little at or below $10^{-4}$ for the primary quantity, but the choice is visible on other checks: in K-b from the off-centre start $\lambda = 10^{-4}$ at step 0.3 reaches 50 of 50, whereas the tuned configuration (chosen on 10 tuning instances, $\lambda = 10^{-6}$, step 0.1) reaches 48. I report that as an observation, not a result, since the 50 was not the tuned choice.

**Differences from RESULTS 11 (wider 24-value grid).** $D$ off-centre K-c is 29 here against 30 there; $L$ is 13 against 14, and 27 against 28 from $p = 0$. All other $L$ and $D$ counts are within 3 of RESULTS 11 and none changes a conclusion. The two $D$ misses in K-b (48 of 50) are the same instances (slow convergence near the hull boundary, RESULTS 11).

**Limits.** Synthetic, small dimension (4 to 12), keys equal to values, noiseless exact targets, one instance family, plain Adam defaults. Nothing here concerns learned encoders or the case where the dual loss is unavailable (J5, values different from keys), which is where a preconditioned fix would matter practically. No novelty claim (`docs/PRIOR_ART_STAGE4.md`). I did not test why the natural step fails at large step sizes on the obtuse instance; a plausible but untested reason is that at saturation $\Sigma_p$ is rank-deficient, so the step drops the component of the residual outside its range.

**Disclosures.** Worktree `wt_fix` was created for this run at commit e6f9b6d. `scripts/verify_claims.py` now accepts a numeric path segment as a list index (one-line change; all 294 claims verify). Claims added: 84, ids `s4.fix.*`.

### AMENDMENT 26 (2026-12-20, before any code or run for it): does the preconditioner fix survive when values differ from keys? (Stage 4 JEPA-SVM, step J5)
**Why.** RESULTS 13 showed that on instances with keys equal to values and $n = 1$, a damped step $(\Sigma_p + \lambda I)^{-1}\nabla L$ removes the squared-loss trap (13 to 30 of 30 off-centre), while Adam does not (17 of 30). In those checks the step equals the dual-loss step up to damping, so it does not show that anything useful exists when the dual loss is unavailable. A JEPA-style predictor pools value vectors that are a projection of the tokens, not the tokens themselves. This amendment tests the same arms when $v_t = V x_t$.

**Setup.** Tokens $x_t \in \mathbb R^4$ ($T = 6$, i.i.d. standard normal), scores $x_t^\top p$, weights $s = \mathrm{softmax}(Xp)$, pooled key $m_x = \sum_t s_t x_t$, prediction $m = V m_x$ (linear values), target $y = V x_o$ where $o = \arg\max_t x_t^\top p_s$ for a planted $p_s$ (as K-c). Loss $L = \tfrac12\|m - y\|^2$. With $r = V m_x - y$, $\nabla_p L = \Sigma_x(p)\,V^\top r$, where $\Sigma_x$ is the covariance of the tokens under $s$. The registered natural step is $p \leftarrow p - \eta\,(\Sigma_x + \lambda I)^{-1}\nabla_p L$, which for $\lambda \to 0$ is $p \leftarrow p - \eta V^\top r$ (gradient descent on $L$ in the pooled-key space, a step that does not depend on $\Sigma_x$). $V$ is known to the learner and fixed in J5a; it is learned in J5b.

**J5a (confirmatory for this amendment).** $V = Q\,\mathrm{diag}(\sigma)$ with $Q$ a random orthogonal matrix and $\sigma$ log-spaced from 1 down to $1/\kappa$, for $\kappa \in \{3, 30\}$. Instances: 10 tuning (seeds 100 to 109) and 30 scored (seeds 0 to 29), $n = 1$ sample each. Starts: the off-centre start of AMENDMENT 23 (with the target token taken as $x_o$) and $p = 0$. Arms: L, A-L (Adam), N-L (damped natural step), each tuned with 24 configurations as in AMENDMENT 25 (same grids, tie rules and 200,000 steps), plus **DV**, the oracle $p \leftarrow p - \eta V^\top r$ with 24 step sizes in [0.01, 30]. Pass: cosine of $p$ to the key-space Att-SVM direction of the planted token at least 0.95 (as K-c). Reported also: final pooled-key error $\|m_x - x_o\|$ and the trap fraction (final top token is not $x_o$).

**J5b (exploratory, no predictions).** Same instances with $V$ learned jointly, initialised at $V_0 = I$, updated by the same rule as $p$ (plain gradient for L and N-L, Adam for A-L) with $\nabla_V L = r\,m_x^\top$. The loss does not identify the selected token when $V$ can adapt (many $(p, V)$ solve it), so there is no pass criterion; I report the final loss and whether the planted token carries the top weight, and I do not interpret it beyond that. $\kappa = 3$ only.

**Script and files.** `scripts/50_jepa_values.py` (new, written after this amendment) will check its $V = I$ case against script 49 to 1e-12 in a `--selftest`, write partial results to `results/logs/` after every unit with resume, and write `results/stage4_jepa_values.json`. Run from a clean worktree.

**Predictions, set now (probability in brackets). Primary quantity: J5a off-centre start, instances passing of 30.**
- **P-J1 (the trap persists with $V \ne I$).** L passes at most 20 of 30 for both $\kappa = 3$ and $\kappa = 30$ [60%].
- **P-J2 (the natural step removes it).** N-L (tuned) passes at least 27 of 30 for both $\kappa$ [55%].
- **P-J3 (Adam does not).** A-L passes at most 22 of 30 for both $\kappa$ [60%].
- **P-J4 (the natural step tracks the oracle).** N-L is within 3 passes of DV for both $\kappa$ [60%].
- **P-J5 (conditioning).** N-L at $\kappa = 30$ passes at least as many as at $\kappa = 3$ minus 2 [60%].

**Kill rule and meaning.**
- If N-L passes at most 20 of 30 for either $\kappa$ (P-J2 fails by more than 6), the claim that a Fisher-damped step removes the trap for non-identity values is dropped and the fix line stops at RESULTS 13.
- If L passes at least 25 of 30 for both $\kappa$, the trap disappears with $V \ne I$ and the practical claim is dropped.
- If P-J1 to P-J4 mostly hold: the trap and its fix generalise to a linear value projection, and the next step is a real-embedding test with a learned $V$ (a separate amendment).

**Limits.** Linear values only, known $V$ in J5a, $n = 1$ (the regime where RESULTS 13 found a trap; $n = 20$ had none), $d = 4$, synthetic Gaussian tokens, noiseless exact targets, one planted-vertex family. Nothing here concerns noisy targets (J4), multi-head attention, or non-linear value networks. The J5b design cannot identify the selected token, so it is descriptive. No novelty claim (`docs/PRIOR_ART_STAGE4.md`).

**AMENDMENT 26a (2026-12-20, before the scored run): details and what was seen.** (1) One matrix $V$ per $\kappa$ is used for all instances: $Q$ is the orthogonal factor of a QR decomposition of a standard-normal matrix with seed 777, and $\sigma$ is log-spaced from 1 to $1/\kappa$. (2) J5b has no pass criterion, so its step size is chosen on the 10 tuning instances by the lowest median final loss (ties: smaller step, then larger $\lambda$ for N-L). (3) The key-space target for the off-centre start is $x_o$; the start and tuning protocol are otherwise as AMENDMENT 25. (4) `--selftest` of `scripts/50_jepa_values.py` passes: with $V = I$ its L, DV, N and A steps equal script 49's L, D, N and A steps (max abs difference 0.0 after 300 steps). (5) A 300-step smoke run of the full pipeline was seen before the scored run (not scored; 40 units). It showed that J5b reaches a median final loss of about zero within 300 steps (with $V$ free and $n = 1$ the loss is trivially fit) and that the planted token is not on top in 80 to 97% of instances in J5b; this confirms that J5b cannot identify the selected token and is descriptive only. J5a numbers at 300 steps are not informative and are not used. (6) Run on 3 worker processes alongside the AMENDMENT 24 run.

### RESULTS 14 (2026-12-20): J5, does the preconditioner fix survive linear values? (AMENDMENTS 26, 26a; `results/stage4_jepa_values.json`, git 6972fae, dirty = false, 40 units, 857 s on 3 workers)
Synthetic $n = 1$ instances, $v_t = V x_t$, $d = 4$, 200,000 steps, configuration chosen on 10 tuning instances (24 configurations per arm), 30 scored instances. A 300-step smoke run was seen before (AMENDMENT 26a). Pass = cosine of $p$ to the key-space Att-SVM direction at least 0.95; the trap fraction is the share of instances whose final top token is not the planted one. N-L is shown at the damping chosen on tuning.

| J5a, off-centre start | $L$ | A-L | N-L (tuned $\lambda$) | DV (oracle) |
|---|---|---|---|---|
| $\kappa = 3$ pass of 30 | 8 | 18 | 16 ($10^{-2}$) | 2 |
| $\kappa = 3$ trap fraction | 0.30 | 0.03 | 0.03 | 0.00 |
| $\kappa = 30$ pass of 30 | 6 | 11 | 6 ($10^{-4}$) | 1 |
| $\kappa = 30$ trap fraction | 0.30 | 0.13 | 0.07 | 0.00 |

N-L passes at fixed $\lambda = 10^{-2}$ / $10^{-4}$ / $10^{-6}$ / $10^{-8}$: 16 / 12 / 5 / 4 at $\kappa = 3$ and 10 / 6 / 4 / 2 at $\kappa = 30$. From $p = 0$: $\kappa = 3$ $L$ 26, A-L 19, N-L 27, DV 8; $\kappa = 30$ $L$ 20, A-L 19, N-L 16, DV 0.

**Scored against AMENDMENT 26.**
- **P-J1 (trap persists with $V \ne I$).** **Held**: $L$ passes 8 and 6 of 30, both at most 20.
- **P-J2 (N-L passes at least 27 for both $\kappa$).** **Missed**: 16 and 6.
- **P-J3 (A-L at most 22 for both).** **Held**: 18 and 11.
- **P-J4 (N-L within 3 of DV).** **Missed**: 16 against 2, and 6 against 1.
- **P-J5 (N-L at $\kappa = 30$ at least as many as at $\kappa = 3$ minus 2).** **Missed**: 6 against 16.
- **Kill rule.** **Fires**: N-L passes at most 20 of 30 for both $\kappa$. Under the registered rule, the claim that a Fisher-damped step removes the trap for non-identity values is dropped, and the fix line stops at RESULTS 13.

**What the registered criterion hides (post hoc, descriptive).** The pass criterion measures the direction of $p$ against the Att-SVM direction, and it is a poor measure of a trap here. DV, the oracle step, has a trap fraction of 0.00 at both $\kappa$ and a median pooled-key error $\|m_x - x_o\|$ of 0.001 and 0.006, yet passes 2 and 1 of 30; its chosen step size (0.01) is the smallest of its grid. N-L at $\kappa = 3$ has a trap fraction of 0.03 against 0.30 for $L$, and A-L has 0.03 and 0.13. By trap fraction, all three alternatives to $L$ reduce traps, with DV the cleanest and N-L better than $L$ at both $\kappa$ (0.03 and 0.07 against 0.30). I read this as: with $V \ne I$ the natural step can drive the loss to a small value without $p$ growing toward the Att-SVM direction, so a direction criterion counts it as a failure. I did not test that reading, and the registered verdict stays "missed" and "kill rule fires". Because DV and N-L were tuned on the pass count, which they score low on, their tuned configurations are poor choices under the trap criterion; a rerun that tunes on the trap fraction would need a new amendment.

**J5b (exploratory).** With $V$ learned from $V_0 = I$ the final loss is about zero in every arm (so the loss does not identify the selected token), and the planted token is on top in at most 7 of 30 instances in any arm. Nothing is concluded.

**Limits.** Linear known $V$, $n = 1$, $d = 4$, synthetic tokens, one planted-vertex family, direction criterion as registered. Nothing about noisy targets (J4) or learned encoders.

**Disclosures.** Worktree `wt_val` was created for this run at commit 6972fae; the run shared the machine with the AMENDMENT 24 run. Claims added: 68 (`s4.vals.*`).

### RESULTS 15 (2026-12-20): decoupling controls ORTH and SHUFW (AMENDMENT 24; `results/stage4_decouple_dev.json`, git a3a9689, dirty = false, 10 jobs, 8,812 s on 4 workers)
Dev split only. Gap = M1 − M2 dev log loss (negative: attention worse than mean pooling), $k = 64$ pool distractors, same seeds as the RESULTS 12 diagnostic. $\Delta$ = gap(condition) − RESULTS 12 pool gap in the same cell. No full smoke run was made before the scored run (the transforms were checked on a small sample: ORTH leaves $w \cdot x \approx 10^{-7}$, SHUFW std 0.73 against the pool's 0.75).

| Cell | Pool gap (R12) | ORTH gap | $\Delta_{\mathrm{ORTH}}$ | SHUFW gap | $\Delta_{\mathrm{SHUFW}}$ |
|---|---|---|---|---|---|
| E1 sst2 | −0.0385 | −0.1035 | −0.065 | −0.0506 | −0.012 |
| E1 fpb | −0.1149 | −0.1060 | +0.009 | −0.1039 | +0.011 |
| E1 tfn | −0.0631 | −0.0483 | +0.015 | −0.0649 | −0.002 |
| E2 fpb | +0.0036 | −0.0005 | −0.004 | +0.0001 | −0.003 |
| E2 tfn | −0.0037 | −0.0168 | −0.013 | −0.0097 | −0.006 |

Share of pool-token variance along $w$: 0.0005 to 0.002. Foreign-target fraction: 0.00 to 0.01 under ORTH, 0.60 to 0.78 under SHUFW. The 99% bootstrap intervals for the gaps are in the JSON and claims; the E1 intervals exclude 0 in all six E1 jobs, the E2 intervals include 0 in all four.

**Scored against AMENDMENT 24.**
- **P-Y1 (ORTH recovers more than 0.03 in at least 2 of 3 E1 cells).** **Missed**: 0 of 3 ($+0.009$, $+0.015$, $-0.065$).
- **P-Y2 (marginal versus coupling, SHUFW in the E1 cells).** **Marginal reading holds**: $|\Delta_{\mathrm{SHUFW}}| \le 0.03$ in 3 of 3. This is weak evidence, since ORTH did not change the loss either, so nothing about $w$ moved the gap.
- **P-Y3 (E2 sanity, at most 0.03 in at least 3 of 4).** **Held**: 4 of 4 (largest 0.013).

**Reading under the registered table.** P-Y1 failed, so the loss does not come from the sentiment direction as measured by $w$, and neither H-conf nor H-sel is supported by this control. The pre-registered "P-Y1 holds and marginal holds" row does not apply. The earlier RESULTS 12 P-X1 H-conf pass (G-cov distractors separable from real tokens) stays a separability observation, not a confirmation.

**One unexplained cell.** E1 sst2 ORTH is 0.065 worse than the pool gap, the opposite of the predicted direction. I have not tested why. One candidate: the ridge direction $w$ on SST-2 carries more of the useful signal in the mean-pool baseline than in the attention model, so removing it from distractors helps M2 more. This is a guess, not a result.

**Limits.** Dev split only, no test scoring. Single seed per cell. $w$ is a linear direction; non-linear sentiment structure in the pool is not removed. E1|fpb and E1|tfn are non-confirmatory cells (AMENDMENT 21).

**Disclosures.** Worktree `wt_dec` at a3a9689 (with junctions to `data` and `cache`). Script 48 imports script 46 by `importlib`. The run shared the machine with the script 49 and 50 runs. Claims added: 50 (`s4.decouple.*`), 412 in total, all verified with `verify_claims.py --strict`.

## AMENDMENT 27 (2026-12-20): direction versus magnitude, confirmatory protocol (registered before any fresh-seed run)

**Status of the evidence so far.** A preliminary replay (not recorded in this file, run by an earlier assessment on the stored OVER-test trajectories, seeds 1000 to 1019) rescaled the step-1,000 attention vector to the norm of the step-5 vector and reported better test accuracy at $\rho \in \{1, 2, 4\}$. The checkpoints 5 and 1,000 were chosen after the scored trajectories had been inspected, so that replay is exploratory. On 2026-12-20, before writing this amendment, I re-implemented the intervention (`scripts/direction_magnitude.py`, selftest: GD step 5 matches an independent numpy gradient to $3 \times 10^{-16}$) and ran it on seeds 1000 to 1019 with a fresh and larger test set (10,000 sequences per seed, test seeds $10^7 +$ seed; 1,000 steps; $\rho \in \{1,2,4\}$; 120 s). I saw these results: median paired accuracy gain from restoring the early norm on the late direction was +2.9, +6.2 and +0.9 percentage points at $\rho = 1, 2, 4$ (positive in 19, 20 and 20 of 20 seeds); log loss improved in 20/20 seeds at $\rho = 1, 2$ and worsened in 20/20 at $\rho = 4$; the late direction was slightly worse than the early direction at the early norm at $\rho = 2$ ($-1.4$ points); uniform pooling beat the late GD model at $\rho = 1, 2$; the planted-key direction at the late norm reached 77.8% at $\rho = 2$. A one-seed smoke run (seed 9000, $\rho = 2$, 1,000 steps) was also seen. Those seeds and results are exploratory. The predictions below use them as priors and are not confirmatory evidence about them.

**Model and data (unchanged from the OVER-test of AMENDMENT 13).** Planted-token model, fixed head $v = e_0$, learned attention vector $p$, logistic loss, full-batch GD from $p = 0$ with learning rate 2, float64, $n = 48$, $T = 24$, $d = 96$, $a_v = a_k = \rho$. Test: 10,000 fresh sequences per seed (seed $10^7 + s$). Validation: 4,000 fresh sequences (seed $2 \times 10^7 + s$), used only by the validation-selected arms.

**Arms (all evaluated on the same test sequences, paired).** Early checkpoint $e = 5$, late checkpoint $l = 1000$ (fixed now; the choice is post-exploration and is disclosed as such).
- Factorial: early direction early norm (ED-EM = $p_e$), ED-LM ($\hat p_e \|p_l\|$), LD-EM ($\hat p_l \|p_e\|$), LD-LM ($p_l$).
- Baselines: uniform pooling ($p = 0$); oracle key direction $e_1$ at the early and late norms; planted-token Att-SVM direction (training-set planted positions) at the early and late norms when feasible; plain GD at every grid step up to $10^5$ with validation-selected stopping (by loss and by accuracy); the late $p$ times $\beta \in \{2^{-8}, \dots, 2^{2}\}$ with $\beta$ chosen on validation (by loss and by accuracy); L2-regularised GD with $\lambda \in \{10^{-3}, 10^{-2}, 10^{-1}, 1\}$, 5,000 steps, chosen on validation; GD at fixed norm $\|p_e\|$ (projected GD from $p_e$, 995 steps).
- Tuning effort: no arm is tuned on test; the validation-selected arms get 22, 11 and 4 candidates; the factorial and oracle arms have no tuning.

**Primary metric.** Paired test accuracy difference LD-EM minus LD-LM at $\rho = 2$, per seed, median across seeds with a 99% percentile bootstrap interval (10,000 resamples over seeds). The seed (an independent draw of training data) is the unit; test sequences within a seed are paired, not independent. Secondary: paired test log loss (LD-LM minus LD-EM), the other factorial contrasts, and all baselines.

**Seeds and stopping rule.** Stage A: seeds 5000 to 5039 (40), $\rho \in \{1, 2, 4\}$, 100,000 steps. Stage B (regime discrimination, $\rho = 2$ for the signal-strength cells; seeds 6000 to 6019, 20 per cell): $n \in \{24, 96, 192\}$ at $d = 96$; $T \in \{8, 48\}$; $d \in \{48, 192\}$ with $n = d/2$; $(a_k, a_v) \in \{(0.5, 2), (2, 0.5)\}$. All seeds are run; no seed is added, dropped or replaced; a failed or non-finite seed is reported and counted as a miss. The run is made from a clean worktree at the commit containing this amendment.

**Predictions (probability in brackets).**
- **P-D1 (primary).** At $\rho = 2$, median LD-EM minus LD-LM accuracy is at least 0.03 and its 99% interval excludes 0 [85%].
- **P-D2 (magnitude, not direction, carries the effect).** At $\rho = 2$, the median magnitude effect (LD-EM minus LD-LM) exceeds the median direction effect at the early norm (LD-EM minus ED-EM) by at least 0.03 [80%].
- **P-D3 (accuracy and log loss dissociate at $\rho = 4$).** Restoring the early norm raises accuracy in at least 90% of seeds and worsens log loss in at least 90% of seeds [85%].
- **P-D4 (they agree at $\rho = 2$).** Restoring the early norm lowers log loss in at least 90% of seeds [80%].
- **P-D5 (cheap baselines recover the effect).** At $\rho = 2$, the median accuracy of the validation-selected-$\beta$ arm (chosen by accuracy) minus LD-LM is at least 75% of the median of LD-EM minus LD-LM [70%].
- **P-D6 (uniform pooling).** At $\rho \in \{1, 2\}$, uniform pooling beats LD-LM by a median of at least 0.02 [70%].
- **P-D7 (direction error is the larger loss).** At $\rho = 2$, the oracle key direction at the late norm beats LD-LM by a median of at least 0.10 [80%].
- **P-D8 (sample size).** In Stage B, the median magnitude effect at $n = 192$ is smaller than at $n = 24$ by at least 0.02 [45%].
- **P-D9 (weak key).** In Stage B, the median magnitude effect with $(a_k, a_v) = (0.5, 2)$ is smaller than the Stage A $\rho = 2$ effect by at least 0.02 [45%].

**Failure criteria.** If P-D1 fails, I conclude that growth of the attention norm is not established as a reproducible component of the degradation in this model, report the factorial table as it stands, and look at direction error (cosine to the key direction, token recovery) as the best-supported alternative; no claim about the norm mechanism is made. If P-D2 fails with P-D1 held, the effect is attributed to both. P-D3 failing means the accuracy and loss readings of the intervention do not dissociate and the "accuracy versus probabilistic risk" statement is dropped.

**Not predicted, reported.** All cells of the arm table; norms; cosines to the key direction; top attention mass on test; late-checkpoint token recovery; feasibility counts of the planted Att-SVM; results at the 100,000-step checkpoint.

**Limits fixed now.** Synthetic planted-token model, fixed value head, one learning rate, full-batch GD. The result is about this model and says nothing about transformers in general.

### RESULTS 16 (2026-12-20): direction versus magnitude, confirmatory (AMENDMENT 27; `results/dm_confirm_A.json`, `results/dm_confirm_B_*.json`, scored in `results/dm_scored.json`; runs at git e23d5c6 from worktree `wt_dm`, dirty = false; scoring at 9d4b551 from worktree `wt_score`, dirty = false)
Stage A: 40 fresh seeds (5000 to 5039) at $\rho \in \{1, 2, 4\}$, 100,000 steps, about 25 minutes on 3 workers. Stage B: 20 seeds (6000 to 6019) in each of nine cells at $\rho = 2$ (5,000 steps; the late checkpoint is still 1,000). All seeds were kept; none failed. Paired test accuracy differences are medians over seeds with 99% percentile bootstrap intervals, evaluated on 10,000 test sequences per seed. Claims: 123 (`dm.*`), 535 in total, all verified.

**Stage A, factorial effects on test accuracy ($e = 5$, $l = 1000$).**

| $\rho$ | Magnitude effect (LD-EM − LD-LM) | Direction effect (LD-EM − ED-EM) | Log loss improves with early norm | Median norm early / late | Oracle key at late norm vs LD-LM | Uniform pooling vs LD-LM |
|---|---|---|---|---|---|---|
| 1 | +0.027 [0.023, 0.030] | +0.000 | 40/40 | 1.36 / 8.13 | +0.062 | +0.060 |
| 2 | +0.061 [0.056, 0.068] | −0.013 | 40/40 | 1.60 / 7.75 | +0.149 | +0.034 |
| 4 | +0.008 [0.007, 0.009] | −0.003 | 0/40 | 1.87 / 3.72 | +0.012 | −0.188 |

Accuracy rises when the early norm is restored in 40 of 40 seeds at every $\rho$.

**Baselines at $\rho = 2$ (median paired accuracy gain over the late GD model).** Validation-selected temperature +0.087, validation-selected stopping +0.080, L2-regularised GD +0.086, fixed-norm GD +0.085, uniform pooling +0.034, oracle key direction at the late norm +0.149. The planted-token Att-SVM was feasible in 39 of 40 seeds.

**Scored against AMENDMENT 27.**
- **P-D1 held** (+0.061, interval excludes 0, threshold 0.03).
- **P-D2 held** (magnitude minus direction effect +0.080, threshold 0.03).
- **P-D3 held**: at $\rho = 4$ accuracy rises in 40/40 seeds and log loss worsens in 40/40.
- **P-D4 held**: at $\rho = 2$ log loss improves in 40/40.
- **P-D5 held**: the validation-selected temperature gains +0.087, at least 75% of the +0.061 rescaling effect.
- **P-D6 held**: uniform pooling beats late GD by +0.060 and +0.034 at $\rho = 1, 2$.
- **P-D7 held**: oracle key direction at the late norm gains +0.149.
- **P-D8 missed, in the opposite direction**: the magnitude effect grows with $n$ (+0.042 at $n = 24$, +0.073 at $n = 96$, +0.078 at $n = 192$), where I expected it to shrink by 0.02.
- **P-D9 missed**: with a weak key and strong value $(a_k, a_v) = (0.5, 2)$ the effect is +0.055, against +0.061 in stage A (difference 0.006).

**Stage B cells.** Magnitude effect on accuracy, median [99% interval]: $T = 8$ +0.055; $T = 48$ +0.062; $d = 48$ (with $n = 24$) +0.057; $d = 192$ (with $n = 96$) +0.065; strong key and weak value $(2, 0.5)$ +0.013 (accuracies near chance, 0.52 to 0.54). The direction effect is between −0.022 and +0.013 in every cell. Log loss improves with the early norm in all seeds of every cell except $n = 192$ (95%).

**Reading.**
- In this model, at $\rho \le 2$, the late GD attention vector is far more concentrated than is good for held-out accuracy and log loss (norm about 8 against 1.4 to 1.6 early), and part of the shortfall is recovered by shrinking the norm without changing the direction. The direction itself does not improve between step 5 and step 1,000 (cosine to the key axis 0.61 at step 5, 0.55 at step 1,000 at $\rho = 2$), so in this model the direction does not improve with more training, and its small decline (a median paired effect of −0.013 at $\rho = 2$) is far smaller than the magnitude effect.
- The oracle direction at the same late norm is +0.149 above the late model, so most of the gap to the best possible accuracy at $\rho = 2$ is direction error, which no choice of scale removes. Magnitude is the recoverable part.
- The simple remedies (validation temperature, early stopping, L2, fixed norm) recover or exceed the rescaling gain, so the effect is not specific to my intervention. They also do not say that attention is learning a good selector.
- At $\rho = 4$ rescaling to the early norm raises accuracy by 0.8 points but worsens log loss in every seed: the accuracy-optimal and the log-loss-optimal concentrations differ.
- The effect is not specific to $\rho = 2$, but it is a two-sided story at $\rho = 1$: uniform pooling is better than the late GD model by 6 points, so the attention model's problem there is that it is worse than no attention.

**Not shown.** Nothing here says why the signal is weak, or that low signal-to-noise causes the failure; the intervention changes concentration only. The checkpoints (5 and 1,000) were chosen after exploratory inspection; stage A is a fresh-seed test of that choice, not of every checkpoint pair. The early direction at step 5 is close to a one-step estimator, and I have not tested other early checkpoints. The stage B cells use 5,000 steps and 20 seeds each, and each cell changes one factor from the base only approximately, because $n$ and $d$ move together in two cells.

**Disclosures.** The exploratory reproduction on seeds 1000 to 1019 (`results/dm_exploratory_repro.json`, same code at e23d5c6) is not confirmatory. A smoke run on seed 9000 was seen. Worktrees `wt_dm` and `wt_score` were created for these runs. I wrote outputs to an ignored log directory during the run and copied them into `results/` afterward, so manifests stay clean. The main working tree has other uncommitted files, so scoring was run from a clean worktree.

## AMENDMENT 28 (2026-12-20): optimal attention concentration, data-free part (registered before the computation is run)

**What is computed.** For the planted-token model with a fixed attention vector $p$ independent of the test sequence, the population accuracy and logistic loss of the pooled score $f = \sum_t s_t v^\top x_t$, $s = \mathrm{softmax}(\beta X p)$, depend on $p$ only through three scalars $(\|p\|, p_{\mathrm{key}}, p_{\mathrm{val}})$ (exact for Gaussian tokens). When $p_{\mathrm{val}} = 0$ this is Corollary 3.3: with logit scale $b = \beta \|p\|$ and $\kappa = a_k \cos\theta$, $\cos\theta = p_{\mathrm{key}} / \|p\|$, tokens have logits $b (Z_t + \kappa \mathbf 1\{t = 1\})$ and $\mathrm{Acc}(b) = E\,\Phi(a_v s_1 / \|s\|_2)$. Implementation: `src/attnmargin/concentration.py` (tests pass: zero scale gives $\Phi(a_v / \sqrt T)$; the limit form agrees with the three-scalar form when $p_{\mathrm{val}} = 0$; the three-scalar form agrees with direct evaluation on simulated sequences to 0.008). A label-symmetry slip in the three-scalar form (it assumed $y = +1$) was found and fixed by that last test before any table was computed.
The table is computed by `scripts/concentration_table.py`: $T \in \{8, 24, 48\}$, $a_v \in \{1, 2\}$, $\kappa \in \{0, 0.25, 0.5, 1, 2, 3\}$, 100,000 Monte Carlo draws with a fixed seed, $b$ on a grid of step 0.125 up to 12. No trained model enters.

**Derivation (first order, my own, to be checked by the table).** Writing $u_t = Z_t + \kappa \mathbf 1\{t=1\}$, $s_1 / \|s\|_2 \approx T^{-1/2}\,(1 + b(u_1 - \bar u))$ for small $b$, with $E(u_1 - \bar u) = \kappa (1 - 1/T)$. Hence $d\,\mathrm{Acc}/db$ at $b = 0$ equals $\phi(a_v / \sqrt T)\,(a_v/\sqrt T)\,\kappa\,(1 - 1/T)$, which is positive exactly when $\kappa > 0$. So uniform pooling is not accuracy-optimal for any $\kappa > 0$; for $\kappa = 0$ the first-order term vanishes and the second-order sign is not derived.

**Predictions (probability in brackets).**
- **P-C1.** For every cell with $\kappa > 0$ the accuracy-optimal scale $b^*_{\mathrm{acc}}$ is positive; for $\kappa = 0$ the curve is non-increasing in $b$ in all 6 such cells (monotone to within $2 \times 10^{-4}$) [85%].
- **P-C2.** $b^*_{\mathrm{acc}} \in [0.3, 3]$ in at least 80% of the cells with $\kappa \ge 0.5$ [75%].
- **P-C3.** The log-loss-optimal scale is at least the accuracy-optimal scale, $b^*_{\mathrm{loss}} \ge b^*_{\mathrm{acc}}$, in at least 80% of cells with $\kappa > 0$ [75%].
- **P-C4.** At $b = 1$, the accuracy is within 0.01 of the maximum in at least half of the cells with $\kappa \ge 0.5$ (a scale of order one is nearly optimal over a range of problems, which would justify a label-free rule) [55%].

**Outcome rules.** Whatever the table shows is reported. If P-C4 fails, no label-free fixed-scale rule is proposed. The table is a numerical characterisation, not a theorem; only the first-order statement above is derived, and the second-order statement for $\kappa = 0$ is a numerical observation.

### RESULTS 17 (2026-12-20): optimal-concentration table (AMENDMENT 28; `results/concentration_table.json`, git 0c12f66, dirty = false, 436 s)
36 cells ($T \in \{8, 24, 48\}$, $a_v \in \{1, 2\}$, six values of $\kappa$), Monte Carlo limit model, no trained model. Claims: 144 (`conc.*`), 679 in total, all verified.

- **P-C1 held.** $b^*_{\mathrm{acc}} > 0$ in all 30 cells with $\kappa > 0$ and the accuracy curve is non-increasing in $b$ in all 6 cells with $\kappa = 0$.
- **P-C2 held.** $b^*_{\mathrm{acc}} \in [0.3, 3]$ in 23 of 24 cells with $\kappa \ge 0.5$ (96%). The exception is $T = 8$, $a_v = 2$, $\kappa = 0.5$ at $b^* = 0.25$.
- **P-C3 held.** $b^*_{\mathrm{loss}} \ge b^*_{\mathrm{acc}}$ in all 30 cells with $\kappa > 0$. The loss-optimal scale is roughly 1.5 to 4 times the accuracy-optimal one, which is the dissociation seen at $\rho = 4$ in RESULTS 16.
- **P-C4 held, narrowly.** At $b = 1$ the accuracy is within 0.01 of the maximum in 15 of 24 cells with $\kappa \ge 0.5$ (62.5%). It fails mainly at $\kappa = 3$ with $a_v = 1$ and for $\kappa = 0.5$ with $a_v = 2$, where the optimum is far from 1.

**Shape.** $b^*_{\mathrm{acc}}$ grows with $\kappa$ (for $T = 8$, $a_v = 1$: 0.25, 0.38, 0.88, 1.62, 2.38 at $\kappa = 0.25, 0.5, 1, 2, 3$), falls as the value signal $a_v$ grows, and depends only weakly on $T$ between 8 and 48. Uniform pooling is accuracy-optimal only at $\kappa = 0$. The gain from the optimal scale over uniform pooling is small when $\kappa \le 0.5$ (at most 0.014 here) and large when $\kappa \ge 2$ (up to 0.29).

**What this is and is not.** It is a numerical characterisation of Corollary 3.3, plus a first-order derivation ($d\,\mathrm{Acc}/db > 0$ at $b = 0$ iff $\kappa > 0$) that the table agrees with. It is not a closed form for $b^*$, and the second-order statement at $\kappa = 0$ (monotone decrease) is a numerical observation only. The limit model assumes $p_{\mathrm{val}} = 0$ and a direction independent of the test sequence; its use for trained models is the next test.

**Disclosures.** Worktree `wt_ct`. The label-symmetry slip in the three-scalar form was caught by the direct-evaluation unit test before the table was run.

## AMENDMENT 28a (2026-12-20): optimal concentration against trained models (registered before the run)

**Order of events.** RESULTS 17 (the data-free table) was computed first. A one-seed smoke run of the script below (seed 9001, $\rho = 2$, 20,000 Monte Carlo draws) was seen before this amendment; it only confirmed that the script runs and gave no input to the predictions. The label-free rule below takes its constant from RESULTS 17, not from any trained-model result.

**Setup.** The OVER model of AMENDMENT 27 ($n = 48$, $T = 24$, $d = 96$, $a_v = a_k = \rho$, learning rate 2, float64), checkpoints $e = 5$ and $l = 1000$, 10,000 test and 4,000 validation sequences per seed. For each checkpoint $p$, the scalars $(\|p\|, p_{\mathrm{key}}, p_{\mathrm{val}})$ are read off and the accuracy and log-loss curves over the multipliers $\beta \in \{2^{k/2}: k = -16, \dots, 4\}$ are predicted two ways: from the three-scalar form (`exact_curves`) and from the limit form with $p_{\mathrm{val}} = 0$, $\kappa = a_k p_{\mathrm{key}} / \|p\|$, $b = \beta \|p\|$ (`limit_curves`). They are compared with the measured test curves. Predictions use $p_{\mathrm{key}}$, which needs knowledge of the planted key axis; they are an oracle plug-in check of the theory, not a method.

**Label-free rule (fixed now).** Rescale the learned $p$ to norm $b_0 = 0.94$, the median of $b^*_{\mathrm{acc}}$ over the 24 cells with $\kappa \ge 0.5$ in RESULTS 17 (0.9375). It uses no labels, no validation data and no knowledge of $\rho$ or the key axis.

**Seeds.** Stage A: 7000 to 7039 at $\rho \in \{1, 2, 4\}$. Stage B: 7100 to 7119 (20 seeds) at $\rho = 2$ for each of $T = 8$, $T = 48$, $n = 24$, $n = 192$ (others at base). No seed is added or dropped; failures are reported as misses. Run from a clean worktree at the commit containing this amendment.

**Primary metric.** Median over seeds, with a 99% percentile bootstrap interval, of the paired test-accuracy gain of the rule over the late GD model ($\beta = 1$) at $\rho = 2$.

**Predictions (probability in brackets), $l = 1000$ checkpoint.**
- **P-C5.** The three-scalar prediction matches the measured accuracy curve: the per-seed mean absolute error over the 21 multipliers has median at most 0.010 at each of $\rho = 1, 2, 4$ [90%].
- **P-C6.** The limit form ($p_{\mathrm{val}} = 0$) has median mean absolute error at most 0.015 at $\rho = 2$ [55%].
- **P-C7.** At $\rho = 2$, the test accuracy at the multiplier chosen by the three-scalar prediction gains over $\beta = 1$ at least 80% of what the best multiplier on the test grid gains (medians) [80%].
- **P-C8.** At $\rho = 2$, the label-free rule gains at least 0.04 over the late model with the 99% interval excluding 0 [65%]; and the median gain is at least half the median gain of the validation-selected multiplier [60%].
- **P-C9.** At $\rho = 4$, the rule worsens log loss relative to the late model in at least 90% of seeds [85%].
- **P-C10.** In Stage B, the rule's median accuracy gain is at least 0.02 in at least 3 of the 4 cells [60%].

**Failure criteria.** If P-C5 fails, the three-scalar reduction is not an adequate description of trained models in this regime and no concentration claim about trained models is made. If P-C8 fails, no label-free rule is proposed. Both are reported in full either way.
**Not predicted, reported.** Early-checkpoint results; the rule at $\rho = 1$ against uniform pooling; the position of the predicted and measured optima; the log-loss curves.

### RESULTS 18 (2026-12-20): optimal concentration against trained models (AMENDMENT 28a; `results/ct_A.json`, `results/ct_B_*.json`, scored in `results/ct_scored.json`; raw runs at git 33672cf from worktree `wt_ctr`, scoring at 64df570 from worktree `wt_cts`, all dirty = false)
Stage A: 40 fresh seeds (7000 to 7039) at $\rho \in \{1, 2, 4\}$. Stage B: 20 seeds (7100 to 7119) in each of four cells at $\rho = 2$ ($T = 8$, $T = 48$, $n = 24$, $n = 192$). All seeds kept; none failed. The scoring script was committed after AMENDMENT 28a and before any outcome was seen. Claims: 64 (`ct.*`), 743 in total, all verified.

**Late checkpoint ($l = 1000$), medians over 40 seeds.**

| $\rho$ | $\|p\|$ | $\cos(p, e_{\mathrm{key}})$ | MAE of accuracy curve, three-scalar form | Gain of label-free rule ($\|p\| = 0.94$) | Gain of validation-selected multiplier | Gain at multiplier predicted by theory | Gain at best test multiplier | Uniform pooling | Rule worsens log loss |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 8.16 | 0.12 | 0.0041 | +0.039 [0.035, 0.041] | +0.062 | +0.061 | +0.063 | +0.060 | 0/40 |
| 2 | 7.77 | 0.52 | 0.0037 | +0.085 [0.078, 0.090] | +0.089 | +0.091 | +0.091 | +0.042 | 3/40 |
| 4 | 3.70 | 0.88 | 0.0017 | +0.013 [0.010, 0.014] | +0.012 | +0.013 | +0.013 | −0.186 | 40/40 |

Stage B, gain of the label-free rule over the late model: $T = 8$ +0.084, $T = 48$ +0.071, $n = 24$ +0.081, $n = 192$ +0.086 (validation-selected: +0.088, +0.081, +0.091, +0.085).

**Scored against AMENDMENT 28a.**
- **P-C5 held**: median curve error 0.0041, 0.0037, 0.0017 at $\rho = 1, 2, 4$ (threshold 0.010).
- **P-C6 held**: limit form (no value component) 0.0050 at $\rho = 2$ (threshold 0.015), even though the median $p_{\mathrm{val}}$ is 0.24 at $\rho = 2$.
- **P-C7 held**: the multiplier chosen by the three-scalar prediction gains +0.091, the same as the best multiplier on the test grid (+0.091).
- **P-C8 held, both parts**: the rule gains +0.085 (interval excludes 0), 96% of the validation-selected gain (+0.089).
- **P-C9 held**: at $\rho = 4$ the rule worsens log loss in 40/40 seeds.
- **P-C10 held**: the rule's gain is at least 0.02 in 4 of 4 cells.

**Reading.**
- In this model, the accuracy curve of a trained attention vector over the temperature multiplier is predicted to within about 0.4 points by a three-number summary of the vector ($\|p\|$, key and value components). Together with RESULTS 17, this means the accuracy-optimal concentration of a trained vector is predicted by theory when the key alignment is known. The multiplier picked by theory and the best multiplier on the test grid agree at the median in every $\rho$ (grid positions $-13$, $-7$, $-4$).
- A fixed logit scale from the data-free table ($\|p\| = 0.94$, no labels, no validation data) recovers 96% of the validation-selected gain at $\rho = 2$ and equals it at $\rho = 4$ and in all four Stage B cells to within about 1 point (the largest gap is 1.05 points, at $n = 24$). The late GD vector has $\|p\| \approx 8$ at $\rho \le 2$, so the rule works because the late vector is over-concentrated by about a factor of eight.
- At $\rho = 1$ the key alignment is small ($\cos \approx 0.12$) and the optimum is nearly uniform pooling: the rule recovers 3.9 points but uniform pooling recovers 6.0. This matches the table, where $b^* \to 0$ as $\kappa \to 0$.
- At $\rho = 4$ the same rule gains accuracy and worsens log loss in every seed, which the table anticipates ($b^*_{\mathrm{loss}}$ is 1.5 to 4 times $b^*_{\mathrm{acc}}$).

**Limits.**
- The theory input uses the planted key axis (oracle). The rule does not use it, but its constant was derived from the table's $\kappa$ range, which is partly the range observed here.
- The result is for this synthetic model with a fixed value head and Gaussian tokens, full-batch GD at one learning rate, and a late checkpoint at 1,000 steps; it says nothing about transformers or real data.
- The rule rescales only the norm; the direction is left unchanged and is still the main error (RESULTS 16: oracle direction +0.149).
- The tie to previous results: validation-selected temperature, early stopping, L2 and fixed-norm training (RESULTS 16) reach the same accuracy; the rule is a cheaper, validation-free way to choose the scale in this model, not a better learner.

**Disclosures.** One-seed smoke run (seed 9001) seen before registration. Worktrees `wt_ctr`, `wt_cts`.

## AMENDMENT 29 (2026-12-20): sharper re-measurement of the nonzero-signal feasibility boundary (registered before any scan)

**Why.** The earlier boundary check (AMENDMENTS 11 to 13) reports a maximum disagreement of 1.2% from first-downcrossing interpolation on a 9-point grid with 60 repetitions, with a Monte Carlo prediction of 60,000 draws. A read-only audit found the measurement and the prediction both carry errors of about the claimed size (docs/AUDIT_2.md). This amendment replaces the estimator and does not change the formula.

**Prediction.** $\alpha_c(\rho, T)$ from `attnmargin.cgmt.alpha_c` with $2 \times 10^6$ draws, five seeds (0 to 4), reported as the mean with its relative standard deviation (`scripts/phase_predict.py`).

**Measurement.** Two cells, $(T, \rho) = (4, 1)$ and $(8, 2)$, at $d \in \{100, 200, 400\}$. Feasibility is the existing LP (`is_feasible`, default HiGHS). For each cell and $d$: 13 values of $\alpha$ at $\alpha_0 \times (0.94 + 0.01 k)$, $k = 0, \dots, 12$, where $\alpha_0 = 1.205$ for $T = 4$ and $1.452$ for $T = 8$ (fixed now, from a 200,000-draw evaluation I saw); $n = \mathrm{round}(\alpha d)$ and the fit uses the actual $n / d$. Repetitions per point: 400 at $d = 100$, 300 at $d = 200$, 150 at $d = 400$. Fresh data seeds `seed0` $= 50 \times 10^6 + 10^7 j$ for scan $j = 0, \dots, 5$ in the order $(4,1,100), (4,1,200), (4,1,400), (8,2,100), (8,2,200), (8,2,400)$ (`scripts/phase_scan` is `scripts/08_phase_l1.py`).
**Estimator.** Pool all trials of a scan and fit $P(\text{feasible}) = \sigma(b_0 + b_1 n/d)$ by maximum likelihood; $\alpha_{50} = -b_0 / b_1$. The relative error is $\alpha_{50} / \alpha_c - 1$ with $\alpha_c$ the mean prediction. Uncertainty: 99% percentile bootstrap over trials (2,000 resamples), conditional on the prediction (the prediction's own relative SD is reported separately, `scripts/phase_fit.py`).

**Predictions (probability in brackets).**
- **P-P1.** At $d = 400$ in both cells $|\alpha_{50} / \alpha_c - 1| \le 0.01$ [75%].
- **P-P2.** The mean of the two signed relative errors at $d = 400$ has magnitude at most 0.005 [55%].
- **P-P3.** The error magnitude at $d = 400$ is at most the error magnitude at $d = 100$ in both cells [55%].
- **P-P4.** The relative standard deviation of the predicted $\alpha_c$ across the five Monte Carlo seeds is at most 0.2% in both cells [90%].
- **P-P5.** The 99% interval of the relative error at $d = 400$ excludes 0 in at most one of the two cells [50%].

**Outcome rules.** If P-P1 fails in either cell, the claim of agreement within about 1% is withdrawn and the boundary is described by the measured errors with their intervals. All six fits are reported with their intervals, whatever they show; no scan is dropped; a scan that does not bracket 0 and 1 in feasible fraction is reported as such. The estimator is not changed after seeing results.

**Limits fixed now.** Gaussian tokens, one query, $a_v = a_k = \rho$, two cells, three dimensions, 6 scans. A pass says the formula is accurate in these cells at these sizes, not that it holds in general.

## AMENDMENT 30 (2026-12-20): order-book study with an unconditional label, full-sample attention diagnostics and microstructure baselines (registered before the scored run)

**Why.** An audit (docs/AUDIT_2.md) found that the Stage 2C pipeline (a) drops windows whose future mid-price does not move, so it predicts direction conditional on a move, with a retained fraction that falls from 41% at 16 messages to 97% at 8,192 and differs by ticker (13.6% for INTC at 16); (b) takes the attention-mass statistic from the first 20,000 test windows (one day, three tickers) and reuses it for every regime; (c) uses 5-minute bootstrap blocks at horizons that span 3 to 78 minutes; and (d) has no queue-imbalance, microprice or order-flow baselines and a tuning grid with chosen values at its edge. This study corrects those.

**Data and honesty about test days.** The same cached snapshots (`cache/stage2c`; Nasdaq ITCH, AAPL, MSFT, INTC, AMZN, GOOGL; top five levels per side; one snapshot per 8 book-changing messages; window of 32 snapshots; window step 8). Dev: 2019-01-30 (train) and 2019-03-27 (validation). Test: 2019-07-30, 2019-08-30, 2019-10-30, 2019-12-30, 2020-01-30. **All five test days were inspected before** (a market-making P&L study, a smoke run and the scored Stage 2C run). No unseen day is on disk. Results here are therefore exploratory with respect to selection and are not confirmatory; the protocol is written so that new days could be substituted unchanged. Fetching new days (several GB each) is not done without the user's go-ahead.

**Label and horizons.** Three classes at horizons $h \in \{16, 128, 1024, 8192\}$ messages: down, flat, up, from the sign of $\mathrm{mid}_{t+h} - \mathrm{mid}_t$ (flat if it is exactly zero). The same windows are used for all arms; the fraction of windows with a move is reported per horizon, per ticker and per day. For continuity with Stage 2C, direction accuracy conditional on a move is also reported (up versus down logit).

**Arms (same tuning budget: 3 learning rates × 2 weight decays, 2 seeds, epoch cap 25 with patience 3, chosen on the validation day by 3-class cross-entropy; tuned once; refit on both dev days with the median chosen epochs, 5 seeds).**
- C0: class prior.
- QI: logistic on top-level queue imbalance and spread (last snapshot). MP: logistic on microprice offset and spread. QIS: logistic on four such features. OFI: QIS plus order-flow imbalance of the top level computed from consecutive snapshots (over the last 1, 4, 16 and 32 snapshots); this is an approximation to message-level OFI, computed on snapshots 8 messages apart.
- L1: logistic on the full last snapshot plus the five derived features. L2: one-hidden-layer MLP (64) on the same.
- EW: logistic on the last snapshot plus exponentially weighted averages (half-lives 4 and 16 snapshots). H2: MLP on the last snapshot and the window mean. F: MLP on the flattened window.
- AC: attention over window positions with content logits $x_t^\top p$ (pooled vector concatenated with the last snapshot, then MLP); AP: learned position logits only; AB: both. These are the incremental-information models: each contains the last snapshot as input, so a gain over L2 is information from history.
No post-hoc temperature arm is included (the temperature question is studied in the synthetic model).

**Attention diagnostics.** For AC, AP and AB, computed over all test windows (every window of every ticker-day), per ticker-day and per horizon: normalised entropy, mass on the last four positions, mean weight per position. Seeds are averaged. Uniform attention has entropy 1 and last-four mass 0.125.

**Uncertainty.** The unit is the ticker-day (25 clusters). Cluster bootstrap, 99%, 10,000 resamples, of the ratio of summed loss to count, for paired differences against C0 and against L2. Overlapping windows within a cluster are not independent; the clusters are the conservative unit. No claim of trading profitability is made from any number here.

**Primary metric.** Pooled test 3-class cross-entropy difference (arm minus L2) with the 99% cluster interval, by horizon.

**Predictions (probability in brackets).**
- **P-L1.** L2 beats C0 at $h = 16$ by at least 0.05 nats pooled over the three tight tickers, with the 99% interval excluding 0 [85%].
- **P-L2.** History adds no information: at $h \in \{16, 128\}$, no arm among EW, H2, F, AC, AP, AB beats L2 by more than 0.005 nats with its 99% interval excluding 0 [55%].
- **P-L3.** At $h = 16$, QIS recovers at least 70% of L1's gain over C0, pooled [60%].
- **P-L4.** At $h = 16$, AB's mass on the last four positions is at least 0.20 in at least 20 of the 25 ticker-days [55%].
- **P-L5.** At $h = 16$, the best arm's gain over C0 is larger in the tight tickers than in the wide ones (AMZN, GOOGL) [80%].
- **P-L6.** L2's gain over C0 is larger at $h = 16$ than at $h = 1024$ [80%].

**Failure criteria.** If P-L1 fails, I report that the unconditional label shows no short-horizon signal over the prior in this feature set and do not argue about history. If P-L2 fails, I report which arm gains, by how much, and with the caveat that all test days were inspected before.
**Not predicted, reported.** All arms at all horizons; retained-move fractions; the per-ticker-day attention table; direction accuracy conditional on a move.
**Limits.** Seven days, five tickers, 2019 to 2020, 2-day dev, windows overlap, snapshot OFI is an approximation, no trading simulation, no transaction costs.

### AMENDMENT 30a (2026-12-20): dev results seen; decomposition recorded before the test run
The dev stage of AMENDMENT 30 finished (`results/order_book_dev.json`, git 2d4e62c, 576 fits, 2,613 s) and I saw the chosen configurations and the validation cross-entropies before the test run. On the validation day at $h = 16$ the history models beat the last-snapshot MLP: AC 0.812, AB 0.814, AP 0.833, H2 0.840 against L2 0.860 and C0 0.940 (cross-entropy, nats). At $h = 128$: AB 0.988, AC 0.988 against L2 1.019. At $h = 1024$ and $8192$ the differences are small (0.003 to 0.004 at 1024; 0.004 at 8192). Chosen learning rates sit at the top edge of the grid (0.03) for several arms at $h = 16$, 128 and 8192 (the grid is not widened; the same grid applies to every arm), so some of the arms are under-tuned.
**Why this matters for the question.** In a three-class label, history can help by predicting whether the mid-price will move at all (recent activity) rather than which way. The test run therefore also records, per ticker-day, the cross-entropy split exactly as $-\log p_y = $ move term (binary: flat versus move) + direction term (up versus down, among moves). This is a change to what the script records, made before any test outcome was seen; the dev stage code path is unchanged.
**Added prediction (probability in brackets).**
- **P-L7.** At $h = 16$ and $h = 128$, at least 70% of the loss gain of AB over L2 (pooled test) comes from the move term rather than the direction term [65%].
- **P-L8.** The direction term alone (conditional on a move) shows a gain of AB over L2 of less than 0.01 nats at $h = 16$ [55%].
All predictions of AMENDMENT 30 stand; P-L2 was written before the dev results and now looks likely to fail on the move term, which is the registered failure path. The test run starts from the commit containing this amendment.

### RESULTS 19 (2026-12-20): order-book study (AMENDMENTS 30, 30a; `results/order_book_dev.json` at git 2d4e62c, `results/order_book_test.json` at 5fa7a39 from worktree `wt_ob2`, scored in `results/order_book_scored.json` at 0dc5098 from worktree `wt_obs`; all dirty = false)
Dev: 576 fits (2,613 s). Test: 240 fits (1,016 s), every arm scored once with the dev-chosen configuration, 5 seeds averaged, 5 test days × 5 tickers = 25 clusters. **All five test days had been inspected before, so everything here is exploratory with respect to selection.** A smoke run of the scoring path on 1,500 windows per ticker-day of the test days (with its prediction outcomes) was seen before the scored run. Claims: 798 (`ob.*`), 1,541 in total, all verified.

**Label and retention.** Fraction of test windows with a mid-price move: 42.8% at $h = 16$, 78.2% at 128, 93.0% at 1,024, 97.5% at 8,192; at $h = 16$ per ticker AAPL 62.6%, MSFT 38.7%, INTC 14.5%, AMZN 65.4%, GOOGL 42.4%. So the earlier conditional-direction pipeline kept 43% of windows at the shortest horizon and 15% of INTC's.

**Test cross-entropy minus the class prior (nats, pooled over 25 ticker-days, 99% cluster interval); negative is better.**

| $h$ | Prior CE | QIS (queue imbalance, microprice, spread) | L2 (last-snapshot MLP) | H2 (last + window mean) | AP (position attention) | AB (content + position) |
|---|---|---|---|---|---|---|
| 16 | 0.984 | −0.047 | −0.068 [−0.104, −0.032] | −0.106 | −0.107 | −0.113 [−0.161, −0.072] |
| 128 | 1.067 | −0.023 | −0.061 [−0.100, −0.031] | −0.072 | −0.072 | −0.072 |
| 1024 | 0.899 | −0.004 | −0.018 [−0.040, −0.002] | +0.004 | +0.004 | −0.009 |
| 8192 | 0.793 | −0.001 | +0.007 | +0.015 | +0.016 | +0.012 |

Against L2 (negative = history helps): at $h = 16$, AB −0.046 [−0.094, −0.005], AP −0.039, H2 −0.039, AC −0.038; at $h = 128$, AB −0.012 [−0.030, +0.002], AC −0.014 [−0.030, −0.001]; at $h = 1024$ every history arm is worse than L2 in the point estimate (AB +0.009 with an interval that includes 0, AP +0.022 and H2 +0.023 with intervals that exclude 0); at $h = 8192$ none helps.

**Scored against AMENDMENT 30 and 30a.**
- **P-L1 held**: L2 beats the prior by 0.091 nats pooled over the tight tickers at $h = 16$ (interval excludes 0).
- **P-L2 missed**: history adds information at $h = 16$ and 128. At $h = 16$ AB, AP, AC and H2 beat L2 by 0.038 to 0.046 nats with 99% intervals excluding 0.
- **P-L3 held**: QIS gains 0.047 against 0.034 for L1 (the 25-feature logistic overfits, so L1 is worse than QIS).
- **P-L4 held**: AB's mass on the last four positions is at least 0.20 in 22 of 25 ticker-days at $h = 16$ (median 0.28; uniform would be 0.125; median normalised entropy 0.59).
- **P-L5 held**: best-arm gain over the prior at $h = 16$ is 0.14 in the tight tickers and 0.04 in the wide ones.
- **P-L6 held**: L2's gain is 0.068 at $h = 16$ and 0.018 at $h = 1024$.
- **P-L7 held**: the move term accounts for 85% of AB's gain over L2 at $h = 16$ and 100% at $h = 128$.
- **P-L8 held**: the direction term gains 0.0068 [0.003, 0.011] at $h = 16$, below the 0.01 threshold, but its interval excludes 0.

**Reading.**
- History carries information about whether the price will move at all (recent activity), on top of the last snapshot. This is most of the gain. It is small for direction: direction accuracy given a move is 61.4% for L2 and 62.7% for AB at $h = 16$.
- The attention content is not what matters. Position-only attention (AP, learned fixed weights over time) and a plain window mean (H2) match content-plus-position attention within the intervals. AC (content only) has median last-four mass 0.146 and low entropy (0.49): it concentrates on a few positions that are not the latest. The earlier reading "attention stays uniform near 0.125" was an artefact of the 20,000-window subsample; with all windows the position-aware model puts 0.28 on the last four.
- Simple microstructure baselines get part of the way. In the wide tickers (AMZN, GOOGL) QIS, OFI and MP are worse than the class prior at $h = 16$ (+0.027 to +0.033).
- At $h \ge 1024$ the history models overfit and L2 is about equal to the prior at 8,192.

**Limits.**
- Five days, five tickers, one 2019 to 2020 sample; all test days inspected before; 25 clusters give wide intervals (the AB gain over L2 at $h = 16$ has a lower bound of −0.094 and upper bound of −0.005).
- Windows within a cluster overlap by 75% and are not independent.
- The OFI features are computed from snapshots 8 messages apart, not from messages.
- Chosen learning rates sit at the top of the grid for several arms, so some are under-tuned.
- Cross-entropy and accuracy differences are not profits; no costs or trading are modelled.

**Disclosures.** Worktrees `wt_ob`, `wt_ob2`, `wt_obs`. The dev stage ran at 2d4e62c and the test stage at the later commit that added the move/direction decomposition (AMENDMENT 30a); the dev code path is unchanged. The 8,192-message horizon spans up to 78 minutes in the wide tickers, so clusters of one ticker-day remain the independent unit.

### RESULTS 20 (2026-12-20): phase-boundary re-measurement (AMENDMENT 29; scans at b97da7e from worktree `wt_ph`, `results/phase_new/`, all dirty = false; fit scored from clean worktree `wt_phs` at b1fd2ec, `results/phase_new_fit.json`, dirty = false)

All six scans were run and none dropped. Each brackets 0 and 1 in feasible fraction. Relative error is $\alpha_{50}/\alpha_c - 1$ with 99% bootstrap interval over trials (conditional on the prediction):

| Cell | d | $\alpha_{50}$ | predicted $\alpha_c$ | rel. error (%) | 99% interval (%) |
|---|---|---|---|---|---|
| T=4, rho=1 | 100 | 1.1989 | 1.1992 | -0.02 | [-0.46, 0.42] |
| T=4, rho=1 | 200 | 1.1992 | 1.1992 | 0.00 | [-0.38, 0.37] |
| T=4, rho=1 | 400 | 1.1963 | 1.1992 | -0.24 | [-0.65, 0.19] |
| T=8, rho=2 | 100 | 1.4547 | 1.4483 | 0.44 | [-0.18, 1.05] |
| T=8, rho=2 | 200 | 1.4529 | 1.4483 | 0.31 | [-0.16, 0.77] |
| T=8, rho=2 | 400 | 1.4514 | 1.4483 | 0.21 | [-0.33, 0.74] |

Predictions:
- **P-P1 held.** At d=400 both magnitudes are below 0.25%, under the 1% bound. The kill rule is not triggered.
- **P-P2 held.** The mean of the two signed errors at d=400 is about -0.015%.
- **P-P3 missed.** In the T=4 cell the d=400 error magnitude (0.24%) exceeds the d=100 magnitude (0.02%). Both are well inside their intervals, so there is no evidence of a trend with d in either direction; the point estimates do not shrink monotonically with d.
- **P-P4 held.** The relative SD of the predicted $\alpha_c$ over the five seeds is 0.14% (T=4) and 0.12% (T=8).
- **P-P5 held.** All six intervals include 0; at d=400 zero cells exclude 0 (at most one allowed).

Score: 4 of 5 held. Interpretation: in these two cells, at these sizes, the derived formula agrees with the LP boundary within about 0.5% and the data cannot distinguish the difference from zero. This is tighter than the earlier "within 1.2%" figure, which used a coarser estimator. It does not establish the formula for other (T, rho) or for correlated tokens. Intervals are conditional on the prediction; including its own relative SD (about 0.1%) does not change the conclusion.

## AMENDMENT 31 (2026-12-20): per-ticker and per-ticker-by-spread class-prior baselines for the order-book study (registered before any such baseline is computed)

**Why.** An adversarial review of the paper noted that the baseline in RESULTS 19 is a class prior pooled over the five tickers, while the move rate differs by ticker (at 16 messages about 14% for INTC against about 65% for AMZN). A model that reads the spread can beat the pooled prior by recovering a ticker's move frequency, which is not microstructure signal. Gains over the pooled prior are therefore not interpretable until per-ticker priors are added.

**Baselines (no training, no tuning).**
- **PT:** per-ticker class prior at each horizon, estimated from the labels of both dev days (the same data the trained arms were refit on).
- **PTS:** per-ticker prior within spread terciles; the spread is the top-of-book spread at the last snapshot of the window; tercile cut points are per-ticker quantiles (1/3, 2/3) of the dev-day windows; add-0.5 smoothing of counts.

**Computation.** Windows, labels, horizons and clusters are exactly those of `results/order_book_test.json` (same code path as `order_book_study.py`; the script must reproduce `n_by_cluster`, `moves_by_cluster` and the pooled-prior `c0_loss` of that file to 1e-6, else the run is invalid). The stored per-cluster arm losses are reused; no model is retrained. Intervals: cluster bootstrap over the 25 ticker-days, 10,000 resamples, 99%, as in `score_order_book.py`. The test days were all inspected before; this is exploratory with respect to selection and is labelled so.

**Predictions (probability in brackets).**
- **P-T1.** At 16 messages PT has lower pooled cross-entropy than the pooled prior with the 99% interval excluding 0 [90%].
- **P-T2.** At 16 messages the last-snapshot MLP (L2) beats PT with the 99% interval excluding 0 [65%].
- **P-T3.** At 16 messages the history attention arm (AB) beats PT with the 99% interval excluding 0 [60%].
- **P-T4.** At 16 messages AB beats PTS with the 99% interval excluding 0 [45%].
- **P-T5.** The microstructure baseline QIS (queue imbalance, microprice, spread) beats PT at 16 messages with the interval excluding 0 [35%].
- **P-T6.** At 128 messages no arm beats PT with the interval excluding 0 [50%].

**Outcome rules.** All results are reported whatever they show. If P-T3 fails (AB does not beat PT at 16 messages with the interval excluding 0), the statement that history adds information at 16 messages is withdrawn in the README and paper and replaced by the measured intervals. If P-T1 fails the pooled-prior concern is not borne out. The approach is not changed after seeing results.

**Limits fixed now.** Per-ticker priors use only dev-day labels; the 25 ticker-days share five calendar days, so intervals are probably too narrow; ticker is a feature a deployed model would also have, so PT is a fair baseline; time-of-day is not controlled.

### RESULTS 21 (2026-12-20): per-ticker prior baselines (AMENDMENT 31; scored from clean worktree `wt_tp` at fde65c7, `results/ticker_prior.json`, dirty = false)

The script reproduced the stored `n_by_cluster`, `moves_by_cluster` and pooled-prior `c0_loss` of `results/order_book_test.json` exactly (assertions in the script). A first run used the wrong horizon unit (messages instead of snapshots) and failed that assertion; it produced no result and the code was fixed before the scored run (commit message records this). Dev-day move rates by ticker at 16 messages: AAPL 0.589, MSFT 0.316, INTC 0.118, AMZN 0.606, GOOGL 0.318.

Cross-entropy at 16 messages (nats per window): pooled prior 0.9836, per-ticker prior (PT) 0.9217, PT within spread terciles (PTS) 0.9203. PT minus pooled is -0.062 (all), -0.075 (tight), -0.028 (wide); at 128 messages -0.057; the spread terciles add at most 0.0014 anywhere.

Differences against PT with 99% cluster-bootstrap intervals (all windows, 16 messages): last-snapshot MLP L2 -0.0056 [-0.044, 0.035]; QIS +0.015 [-0.026, 0.066]; window mean H2 -0.044 [-0.074, -0.013]; position-only attention AP -0.045 [-0.076, -0.010]; content-only attention AC -0.044 [-0.078, -0.006]; history attention AB -0.051 [-0.089, -0.005]. Against PTS, AB is -0.050 [-0.088, +0.0005]. At 128 messages no arm beats PT (AB -0.015 [-0.035, +0.007]); at 1024 and 8192 messages every arm is worse than PT with intervals excluding 0.

Predictions: **P-T1 held** (PT beats pooled prior, interval excludes 0). **P-T2 missed** (L2 does not beat PT). **P-T3 held** (AB beats PT at 16). **P-T4 missed** (AB versus PTS: upper end +0.0005, includes 0). **P-T5 missed** (QIS does not beat PT). **P-T6 held** (no arm beats PT at 128). Score: 3 of 6.

Interpretation. Nearly all of the last-snapshot model's gain over the pooled prior at 16 messages (L2 -0.068) is the ticker's move frequency (PT -0.062); a single snapshot adds nothing detectable beyond ticker and spread tercile. Window-level history does add information beyond PT at 16 messages (about 0.044 to 0.051 nats), and a plain window mean achieves nearly all of it, so the information is an aggregate of recent activity, not content-based selection. The AB-versus-PTS interval touches 0, so the margin over the coarser baseline is not robust. The previously reported statement that history adds information at 16 messages survives against PT; the statements that the last-snapshot model carries microstructure signal and that the simple microstructure baselines are worse than the prior in wide names are explained by the pooled prior. No kill rule fires. Exploratory: test days were inspected before; 25 ticker-days share five calendar days.

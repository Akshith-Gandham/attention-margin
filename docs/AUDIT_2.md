# Audit 2 (2026-12-20): flagship restructure, first pass

Work on branch `flagship-restructure`; rollback point is tag `snapshot-pre-flagship-2026-12-20`. Items marked (agent) come from read-only subagent reports that read the code and saved results; they were not independently re-run by me unless stated.

## Order-book application (Stage 2C), agent audit
- Data: seven ITCH days (2 dev, 5 test), five tickers (AAPL, MSFT, INTC tight; AMZN, GOOGL wide), top 5 levels, window T = 32, one snapshot per 8 book-changing messages. Event files live outside the repo (`../lobreplay/data/events/`).
- **Conditional label.** `scripts/31_stage2c.py:63-64` drops windows whose future mid-price does not move. Retained fraction over all days and tickers: h=16 41.2%, h=128 77.7%, h=1024 92.9%, h=8192 97.4%. Per ticker at h=16: AAPL 61%, MSFT 36%, INTC 13.6%, AMZN 63%, GOOGL 38%. The decay of signal with horizon therefore mixes signal-to-noise with a changing sample.
- **Attention diagnostic.** `scripts/31_stage2c.py:183` takes the attention mass from the first 20,000 test rows, all from the first test day (AAPL, MSFT, INTC and part of AMZN). The same scalar is stored for the "all", "tight" and "wide" regimes (`:298-299`). The values 0.122 to 0.125 show that an attention model initialised at p = 0 stayed near uniform on that subset; they do not show what attention could learn.
- **Dependence.** The block bootstrap uses 5-minute blocks, while horizons of 1,024 and 8,192 snapshots span roughly 3 to 78 minutes, so the long-horizon intervals are too narrow. Five test days and 25 ticker-days are the independent units; windows overlap by 75%.
- **Baselines missing.** No queue-imbalance, microprice, order-flow-imbalance or spread-rule baseline; the tuning grid is 6 configurations and several chosen learning rates sit at the grid edge.
- **Test days are not untouched.** All five were used for a market-making P&L study in the sibling project, and for a smoke run, before the scored run. No unscored day or ticker is on disk. Fresh days would need new ITCH downloads (several GB per day) and need the user's go-ahead.

## Literature (agent; search snippets and abstracts only, not full-text verification)
- Established: Att-SVM implicit bias (Tarzanagh et al. 2308.16898, 2306.13596); global convergence and rates (Vasudeva et al. 2402.05738); separability phase transitions by Gordon/conic geometry (Candès and Sur 2020; Montanari et al. 1911.01544; Amelunxen et al. 1303.6672, not re-checked); direction versus norm under gradient descent on separable data (Soudry et al. 1710.10345, not re-checked); attention degenerating to an MLP in time series (2509.20942).
- **Closest prior work: Barnfield, Cui, Lu, arXiv 2509.25153.** Different model: soft query vector, weak signal embedded in a random subset of tokens of positive samples only, no key/value split; exact high-dimensional test error and loss after two gradient steps, with a "capacity" (largest perfectly separable dataset) stated as a conjecture checked numerically (leave-one-out technique, not CGMT, per the visible text). I read only the abstract and the model section; the theorem statements were not read. Any novelty claim for the Att-SVM feasibility boundary must be limited to its own setting, and the paper must be read in full first.
- Not verified: Sheen et al.; TransLOB; Lyu and Li (no identifier).
- Absence from a shallow search is not evidence of novelty.

## Direction versus magnitude (my own work)
- AMENDMENT 27 registers the confirmatory protocol. An exploratory re-implementation on the old seeds 1000 to 1019 agrees with the preliminary replay qualitatively (see AMENDMENT 27 for the numbers I saw). Confirmatory seeds 5000 to 5039 and 6000 to 6019 run from a clean worktree.

## Phase-transition boundary, agent audit (plus one spot-check)
- Reproduced from the stored files (agent): 8 configurations, 8 x 9 grid points x 60 repetitions = 4,320 trials, signed errors -0.90, -0.53, -1.20, -0.56, -0.93, -0.58, -0.62, +0.92 percent, maximum magnitude 1.20% (T = 4, rho = 2).
- **Correction to the agent's provenance count.** I read the file manifests in `results/phase_score_f3.json`: four of the eight raw scan files have `dirty = true` (T4 rho 1, T4 rho 2, T8 rho 0.5, T8 rho 1), not five. They were produced on two hosts at three commits.
- Weaknesses found (agent; I did not re-run these):
  - The 1.2% is a point estimate with no interval. The bootstrap intervals for the individual crossings are 0.8% to 2.5% wide at each side, about the size of the bias. The theory integral has Monte Carlo error of about 0.3% to 0.6% (60,000 draws) and the agent's recomputation with 400,000 draws moved predictions by up to 0.6%.
  - The crossing estimator is a first-downcrossing linear interpolation of a noisy 9-point curve with 60 repetitions per point; its own bias is the same size as the claimed bias.
  - The 5% tolerance cannot discriminate a formula that is 3% wrong.
  - The two held-out cells were held out of the development scans only; the formula and tolerance were fixed after dev results at d = 100 (this is already disclosed in HYPOTHESES.md).
  - Scope: d = 400 only, T from 4 to 12, rho from 0.5 to 2, Gaussian tokens.
  - The LP uses the default HiGHS tolerance with no sensitivity check.
- The failed finite-dimensional correction (the offset (d-2)/d - 1): the finer C1b estimator found relative errors consistent with zero at d = 200 and 400 at T = 2, rho = 1, so the -2/d account is refuted there; the -0.5% mean offset at T = 4 to 12 may come from the coarse estimator and the 60,000-draw prediction. That last point is the agent's inference and is untested for T > 2.
- **Labels are inconsistent.** THEORY_NOTES calls Theorem 2 "Proved" (internal read only); HYPOTHESES AMENDMENT 11 and RESULTS call the formula heuristic. Unify as "derived by CGMT, proof checked internally, not refereed, verified numerically".
- Corollary 3.3 reduces the optimal-concentration question to one dimension: accuracy depends on beta only through b = beta * M*, with kappa = a_k cos(theta*), T and a_v. A Monte Carlo check by the agent shows an interior maximum for kappa > 0 and a monotone decrease at kappa = 0 (uniform pooling optimal). There is no closed form or uniqueness proof, and C1 validated the formula at beta in {1, 4, inf} only.

## Consequence for the plan
1. Re-measure the boundary with a sharper estimator (more repetitions, a fine grid, a logistic fit of the feasible fraction instead of first-crossing interpolation), a prediction with a stated Monte Carlo error, and at least one new d, using fresh seeds and a registered protocol. Report the result whatever it is.
2. Make the optimal-concentration question the theory deliverable: a registered numerical characterisation of b*(kappa, T, a_v) from Corollary 3.3 and a test of it against trained models.

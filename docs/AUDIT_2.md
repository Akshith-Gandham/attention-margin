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

# Attention Under Weak Signals

**When does optimization drive softmax attention beyond the statistically optimal degree of concentration in noisy, high-dimensional learning problems?**

![Phase boundary, training dynamics and optimal concentration](paper/figures/fig5_optimal_concentration.png)

One-layer softmax attention is trained by gradient descent on a planted-token problem: one of `T` tokens carries the label, the rest are Gaussian noise in `d` dimensions. This repository measures, with pre-registered predictions and paired tests, what happens when the signal is weak and `n/d` is small. Every number below is a row in [`CLAIMS.csv`](CLAIMS.csv), checked against the stored result JSONs by `tools/verify_claims.py --strict` (a bookkeeping check of stored values, not a re-run; `make rescore` re-scores five stored sweeps). A few older manifests are marked dirty; they are listed in the paper appendix.

Paper: [`paper/main.pdf`](paper/main.pdf) (LaTeX source in `paper/`). Pre-registration log and dated scored results (RESULTS 1-21): [`HYPOTHESES.md`](HYPOTHESES.md).

## Findings

| # | Finding | Evidence (claim ids) |
|---|---|---|
| 0 | **The derived feasibility threshold matches linear-programming boundaries.** In two cells, at three dimensions each, the measured 50% crossing is within 0.5% of the prediction and all six 99% intervals include zero (4 of 5 pre-specified predictions held; error does not shrink with d). Two cells only. | `phase.new.*` |
| 1 | **Late-training damage is mostly norm, not direction.** Restoring the early-training norm onto the late-training direction recovers test accuracy; swapping the late direction for the early one at fixed norm does not (it is slightly worse). At signal strength 2 the norm effect is +6.1 points (99% CI 5.6 to 6.8); the direction effect is -1.3 points (CI -2.1 to -0.5). Paired, identical test sequences, 40 fresh seeds. | `dm.A.2.0.mag.*`, `dm.A.2.0.dir.*` |
| 2 | **Concentration helps to first order iff the key direction is positively aligned**, and the best scale is about 1 for the logit scale used here. An exact reduction (norm, key component, value component) gives the population accuracy curve; its derivative at zero scale is positive iff the alignment is positive. That a zero-alignment curve never increases is a numerical observation, not a theorem. | `conc.*`, `ct.*` |
| 3 | **A label-free rule recovers most of the gain.** Rescaling the learned vector to a fixed norm (set from theory, no validation labels) gains +8.5 points at signal strength 2 (CI 7.8 to 9.0), within a point of a validation-tuned scale. At strong signal the rule gains little in accuracy and worsens log loss in 40 of 40 seeds, so it is an accuracy rule, not a calibration rule. | `ct.A.2.0.gain_rule*`, `ct.A.4.0.*` |
| 4 | **Order-book application (exploratory).** On Nasdaq ITCH snapshots, short-horizon history adds information beyond the last snapshot at h=16 (at h=128 the interval includes zero), but about 85% of the gain at horizon 16 is in predicting whether the price moves, not which way. A per-ticker class prior recovers about nine tenths of the last-snapshot model's gain over a pooled prior, so a single snapshot adds nothing detectable beyond ticker and spread; window-level history still beats the per-ticker prior at h=16 (a plain window mean does about as well as attention, position-only attention matches content attention), and nothing beats it at longer horizons. | `ob.*`, `tp.*` |
| 5 | **Nulls and misses are reported.** 7 of 9 direction-vs-magnitude predictions held; 4 of 4 table predictions held; 7 of 7 trained-vector predictions held; 7 of 8 order-book predictions held. A previously proposed finite-dimension correction to the threshold was refuted. | `HYPOTHESES.md` (RESULTS 16-21) |

## Mathematical contribution

* A derived feasibility threshold for the max-margin token-selection problem (Att-SVM) with a nonzero planted signal, via the Convex Gaussian Min-Max Theorem. Status: **derived by CGMT, proof checked internally, not refereed, verified numerically** by direct linear programming. See [`docs/THEORY_NOTES.md`](docs/THEORY_NOTES.md).
* An exact reduction of population accuracy and log loss to three scalars, and a first-order criterion for when concentration helps. See [`src/attnmargin/concentration.py`](src/attnmargin/concentration.py).

What is not new: the max-margin implicit bias, zero-signal separability thresholds, and temperature scaling. The closest prior work found (Barnfield, Cui and Lu, arXiv 2509.25153) uses a different model (a soft query set by two gradient steps and then frozen, a weak signal spread over a token subset in positives, capacity formulas stated as a conjecture) and does not study norm or temperature; I read its text including the capacity derivation (Appendix G), but not the proof of its Corollary 2. Its capacity is derived heuristically from a leave-one-out characterization, not by conic geometry or the CGMT. No priority is claimed. See [`docs/PRIOR_ART.md`](docs/PRIOR_ART.md).

## Limitations

* Synthetic results are for a fixed head and one planted token. Nothing here is a statement about trained transformers on real data.
* The order-book study is exploratory, includes per-ticker prior baselines (3 of 6 pre-specified predictions held), and its 25 ticker-days share five calendar days, so intervals are likely too narrow: all test days had been inspected before the final protocol, and 25 ticker-days are few independent units. No trading result is claimed.
* The feasibility proof has not been refereed.
* The claim "attention fails because of low signal-to-noise" is **not** made.

Full list: [`docs/limitations.md`](docs/limitations.md).

## Reproduce

```
pip install -e ".[dev]"
make test            # unit tests, lint, strict types
make verify          # every CLAIMS.csv row against its result JSON
make figures         # paper figures from stored results
make rescore         # re-score stored sweeps; must match byte for byte
```

Long experiments (hours) and data needs: [`docs/reproduction.md`](docs/reproduction.md).

## Layout

| Path | Contents |
|---|---|
| `src/attnmargin/` | library: model, SVM, CGMT, concentration, metrics, manifests |
| `experiments/` | `phase_transition/`, `theory_checks/`, `generalization/`, `concentration/`, `order_book/`, `make_figures.py` |
| `tools/` | claim verifier, result comparison |
| `paper/` | LaTeX source, bibliography, figures |
| `results/` | result JSONs with run manifests |
| `docs/` | theory, methodology, audits, prior art, limitations |
| `archive/` | discontinued directions and legacy scripts, kept for provenance |

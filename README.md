# attention-margin

![python](https://img.shields.io/badge/python-3.12%2B-blue) ![mypy](https://img.shields.io/badge/mypy-strict-blue) ![ruff](https://img.shields.io/badge/lint-ruff-informational) ![license](https://img.shields.io/badge/license-MIT-green)

**Question.** Theory says one-layer softmax attention trained by gradient descent converges in direction to a max-margin token selector (the Att-SVM of Tarzanagh et al.). Does that picture describe finite training when the signal is weak, and does it help explain why attention is reported to degrade into an MLP on noisy time series?
**Result.** On a synthetic planted-token task (pre-registered, scored on held-out seeds), attention does not simply go diffuse at low signal-to-noise. In the regime with few constraints per dimension (OVER) it sparsifies on the training set at every SNR, but on a token that is not the signal: fresh-data selection is near chance up to rho 1 and does not reach 0.9 until rho 4. In the regime with many constraints per dimension (UNDER) it really does stay diffuse at low SNR, and there the Att-SVM does not exist. The feasibility boundary of the Att-SVM has a closed form at zero signal that I derived and that matches pilot simulations; its scored test is still running.
**Limits.** Synthetic Gaussian data only, nothing here says anything about real markets yet. Several pre-registered predictions failed (below). The closed-form boundary is my own derivation from conic geometry, not yet checked against the literature, and its scored comparison is pending. Stage 2 (real data) has not been run. No independent audit has been done yet.

Every number below is a row of [CLAIMS.csv](CLAIMS.csv), checked against result files with manifests (git SHA, host, seeds) by `scripts/verify_claims.py`.

## The setup

- **Model.** `f(X) = v^T X^T softmax(X W z)` with fixed head `v` and fixed query `z`, logistic loss, full-batch gradient descent from `W = 0`. With a fixed query only `p = W z` matters (checked by a Lemma-1 test), so the model is a softmax over `x_t^T p`.
- **Att-SVM.** The minimum-norm `p` such that the chosen token beats every other token by margin 1. It exists only if those `n(T-1)` constraints are jointly satisfiable, which is a geometric condition on the data.
- **Planted data.** `n` sequences of `T` Gaussian tokens in `R^d`. One token per sequence carries the label and a key signal of strength `rho` (signal over noise). The Bayes accuracy ceiling is `Phi(rho)`.
- **Two regimes, scored once on held-out seeds and configs.** OVER-test (`n=48, T=24, d=96`): the Att-SVM is feasible once rho is large enough. UNDER-test (`n=512, T=32, d=8`): far more margin constraints than dimensions.

## Results

Median over 20 held-out seeds, 99.17% bootstrap CIs (Bonferroni over the pre-registered family).

**OVER-test, step size 2.0, 1e6 steps.**

| rho | fresh-data selection (1e5 steps) | planted Att-SVM feasible (of 20) |
|---|---|---|
| 0.25 | 0.043 [0.038, 0.047] | 0 |
| 1 | 0.052 [0.044, 0.066] | 1 |
| 2 | 0.217 [0.200, 0.236] | 20 |
| 4 | 0.9015 [0.890, 0.919] | 20 |
| 8 | 1.00 | |

Chance is 1/T. Test accuracy is 0.52 at rho 1 and 0.96 at rho 4. At rho 0.25 the training mass on the top token is 1.00 after 1e6 steps, yet fresh-data selection is 0.043: the model concentrates on a token that does not generalise. The score-argmax Att-SVM is feasible in 0 of 20 seeds at rho 0.25 and in 20 of 20 at rho 4.

**UNDER-test, step size 8.0, 1e6 steps.**

| rho | train mass on top token | planted Att-SVM feasible (of 20) |
|---|---|---|
| 0.1 | 0.283 [0.220, 0.373] | |
| 1 | 0.365 [0.347, 0.422] | |
| 2 | 0.751 [0.685, 0.782] | |
| 4 | 0.983 [0.975, 0.996] | 0 |
| 8 | 1.00 | 20 |

At rho 1 fresh-data selection is 0.155 and at rho 4 it is 0.954, and test accuracy at rho 0.1 is 0.506, so low-SNR attention here stays diffuse and useless. At rho 4 the model selects well although no separating Att-SVM exists: soft selection works without a margin solution. The feasibility threshold is bracketed in (4, 8], with an interpolated value of 5.66 (prediction 6.2; the grid is too coarse for a tighter statement).

A step-size check at 2.0 on the same seeds reproduced the low and mid-rho medians, so the diffuse behaviour is not an artefact of the large step.

## Scorecard against the pre-registered predictions

[HYPOTHESES.md](HYPOTHESES.md) was committed before any scored run; amendments are dated and misses are recorded.

| Test | Outcome |
|---|---|
| G1 (reproduce the separable regime) | Pass. Median cosine to the planted-target Att-SVM is 0.982 and to the score-argmax Att-SVM is 0.845 (both far from converged), selection fraction 1.00. |
| T1 (train sparsity at low SNR) | The "attention goes diffuse at low SNR" rival is rejected in OVER; the "sparsify at any SNR" rival holds. |
| T2 (fresh-data selection rises with rho) | **Fail, near miss.** The lower CI bound at rho 4 is 0.8895, below the pre-registered 0.9. |
| T3 (alignment at low SNR) | **Not testable**: the Att-SVM it needs does not exist at rho 0.25. |
| T4 (feasibility threshold) | Pass, resolution-limited (see above). |
| T5 (sparsity below and above the threshold) | **Fail, near miss** at rho 2, where train mass is 0.751 with upper CI 0.782, above the pre-registered 0.7. |
| T6 (sparsification gets slower at low SNR) | **Fail overall.** Spearman is -0.741 in OVER and -0.894 in UNDER; the pre-registered bar is -0.8 in both. |

## A feasibility boundary in closed form

With zero signal, a random token configuration is feasible exactly when `n/d` is below `alpha_c(T) = 1 / delta`, where `delta` is the statistical dimension of the cone of score vectors in which the planted token is the maximum. This comes from the approximate kinematic formula for random subspaces and cones; it gives Cover's value of 2 at `T = 2`. Monte Carlo values:

| T | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| predicted alpha_c | 2.000 | 0.924 | 0.679 | 0.570 | 0.458 | 0.399 |

Pilot simulations at small dimension agreed closely. The scored comparison (held-out seeds at `d = 400` and `800`, pre-registered tolerance in HYPOTHESES.md) is running, so this is not yet a confirmed result. The derivation is mine and unreviewed; the formula is not claimed to be new.

## Not done yet

- Scored Stage 1c runs (the phase diagram), and the signal-dependent boundary (the derivation does not cover nonzero signal).
- Stage 2: frozen-embedding and real time-series data, with baselines and a selectability test.
- Independent blind audit of code and results, a timed `make reproduce`, and the hero charts.
- Exploratory plans, no results yet: a JEPA-style predictor analogue, quantum resource counts under stated oracle assumptions, structured fast solvers. See `docs/` and the HYPOTHESES amendments.

## Reproduce

    pip install -e ".[dev]"
    make test        # fast known-answer tests
    make test-slow   # includes the separable-regime training test
    make verify      # CLAIMS.csv against results/

Scored sweeps run on the main machine in float64. A float32 CPU and GPU parity check on a sample cell agreed with the float64 reference within the tolerances fixed in `docs/K3_PARITY.md`. Some phase-diagram shards run on a second machine after an exact-agreement check on a cell computed on both.

## Layout

- `src/attnmargin/`: data model, Att-SVM solver (QP and feasibility LP), trainer, metrics, manifests.
- `scripts/`: sweeps, scoring, verification, phase-diagram runs.
- `results/`: result JSONs with manifests, tuning and rerun logs.
- `docs/`: prior art, formal setup, notes on scale, kernel and JEPA ideas.
- `HYPOTHESES.md`: pre-registered hypotheses, kill criteria, dated amendments.

MIT licence.

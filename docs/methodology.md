# Methodology

* **Pre-registration.** Hypotheses, predictions, kill criteria and metrics are written in `HYPOTHESES.md` before an experiment is run. Changes are dated amendments. Results are appended as dated RESULTS entries, including misses and nulls.
* **Dev / test discipline.** Tune on dev seeds, score test once, equal tuning effort across arms (same learning-rate grid and weight-decay grid for every order-book model). Anything seen before scoring, including smoke runs, is disclosed in the entry.
* **Fresh seeds.** Test data use seed ranges disjoint from dev (`10_000_000 + s` for test, `20_000_000 + s` for validation in the direction/magnitude study).
* **Paired design.** Arms are evaluated on identical test sequences; effects are paired differences with bootstrap intervals over seeds (99%).
* **Claims.** Every number cited in README or paper is a row in `CLAIMS.csv` pointing at a JSON path in a result file; `tools/verify_claims.py --strict` recomputes the check. Stochastic claims carry intervals.
* **Manifests.** Result JSONs record git SHA, a dirty flag, package versions and seeds. Scoring runs are made from clean worktrees so `dirty=false`.
* **Independent units.** Order-book intervals are cluster bootstraps over ticker-days (25 clusters); overlapping horizons are not treated as independent.
* **Code standards.** `src/` is checked with `mypy --strict` and `ruff`; tests include known-answer checks and an independent numpy gradient check of the trainer.

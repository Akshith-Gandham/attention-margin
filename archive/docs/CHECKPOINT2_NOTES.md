# Checkpoint 2 notes (2026-12-14)

Built: package `attnmargin` (data, svm, model, metrics, manifest), `scripts/verify_claims.py`, CI on ubuntu-latest, Makefile, 12 tests (11 fast, 1 slow). `ruff`, `mypy --strict` and tests pass locally on the main machine (Windows, Python 3.13, torch 2.15 CPU, cvxpy 1.9, float64).

Known-answer tests: hand-solved 2-token, 2-sample and 3-token SVMs; an infeasible instance; the W-space Frobenius solve equals the p-reduction (norm and matrix); Lemma 1 (full-W GD with step lr/|z|^2 equals p-form GD, and W stays rank one); Cover transition for T = 2, a = 0 at d = 60 (feasible at n/d = 1.5, infeasible at 2.6, 20 trials each); generic feasibility for d > T. Separable-regime training test: OVER shape (n=32, T=16, d=64), rho = 6, lr 1.0, 2e4 steps, one seed: selection F = 1.0, cosine to SVM_plant 0.97.

## Observations that matter for later stages (single seed, not a result)

- At rho = 6 the very first gradient step already points at the marker (cosine 0.88 after one step). This is an easy case and says little about convergence to Att-SVM. G1 at rho = 4 on dev seeds is the real reproduction test.
- Training loss plateaus near 0.005 by step 100 because the loss floor is set by the selected token's value score, not by ||p|| growth. Loss is therefore a poor convergence diagnostic here. Direction cosine, ||p|| growth and margin ratio keep moving (margin ratio 0.64 at step 100, 0.84 at 2e4). FORMAL_SETUP's "distance from convergence" list already includes these; the tuning log must not use loss alone.
- The slow test settings (lr 1.0, 2e4 steps) were picked by hand for a smoke test. They are not the dev-tuned values of HYPOTHESES.md and are not logged as tuning.

Not done yet: desktop environment, GPU/CPU float parity check (K3), vectorised multi-seed trainer, Stage 1 sweep scripts, CLAIMS rows.

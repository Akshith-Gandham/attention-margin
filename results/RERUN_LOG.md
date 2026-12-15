# Rerun log (scored runs)

- 2026-12-14 G1 test (OVER-test n=48 T=24 d=96, rho=4, eta=2.0, 1e5 steps, seeds 1000..1019). First run had manifest dirty = true (an untracked log file was created inside the repo before launch); copy kept at `results/logs/test_g1_first_run.json`. Rerun on a clean tree at git 2a5f5ed. No code change. Max absolute difference over F, M, cos_score, cos_plant, norm_p at 1e5 steps for all 20 seeds: 0.0. First-run numbers are identical to the rerun numbers.

## 2026-12-14 OVER-test sweep b4 (test_over_b4_rho*.json)
Run as 7 sequential per-rho invocations (6 workers each) after a memory-pressure kill of the single 16-worker launch (no output written, nothing read). Code identical across all files (git da7025d). Manifests for rho >= 0.25 show dirty=True only because the earlier per-rho result files were untracked while later ones ran; no tracked file differed. Committed afterwards.

## 2026-12-14 UNDER-test sweep b4 (test_under_b4_rho*.json)
n=512 T=32 d=8, eta 8.0, 20 seeds 1000-1019, 1e6 steps, float64 CPU, 8 workers, one invocation per rho. Manifests span several git SHAs and some show dirty=True: later commits only added docs, HYPOTHESES.md amendments and a scoring script, and untracked earlier per-rho result files. src/ and scripts/03_sweep.py were unchanged throughout. No result was read before the sweep ended.

## 2026-12-14 Stage 1c d=400 batch (results/phase_test/a0_T*_d400.json)
Six invocations on the main machine (host MSI), seed0 = 1000, 100 reps, 9-point grids from `results/phase_theory_a0.json`. Manifests span git SHAs a830c34 to ae01b72 and some show dirty=True (earlier outputs of the same batch untracked while later ones ran). `scripts/08_phase_l1.py` and `src/` were unchanged across the batch; only docs, scoring scripts and README changed. Scored once by `scripts/10_score_phase.py` into `results/phase_score_d400.json`.

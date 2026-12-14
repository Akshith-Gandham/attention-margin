# Rerun log (scored runs)

- 2026-12-14 G1 test (OVER-test n=48 T=24 d=96, rho=4, eta=2.0, 1e5 steps, seeds 1000..1019). First run had manifest dirty = true (an untracked log file was created inside the repo before launch); copy kept at `results/logs/test_g1_first_run.json`. Rerun on a clean tree at git 2a5f5ed. No code change. Max absolute difference over F, M, cos_score, cos_plant, norm_p at 1e5 steps for all 20 seeds: 0.0. First-run numbers are identical to the rerun numbers.

## 2026-12-14 OVER-test sweep b4 (test_over_b4_rho*.json)
Run as 7 sequential per-rho invocations (6 workers each) after a memory-pressure kill of the single 16-worker launch (no output written, nothing read). Code identical across all files (git da7025d). Manifests for rho >= 0.25 show dirty=True only because the earlier per-rho result files were untracked while later ones ran; no tracked file differed. Committed afterwards.

# Tuning log (dev seeds 0..9, OVER-dev n=32 T=16 d=64, rho=4, 1e5 steps, float64 CPU, main machine)

Round 0 (failed launch): 18 workers each loaded OpenBLAS with a full thread pool and ran out of memory; no results. Not counted. Fix: BLAS threads = 1, 10 workers.

Round 1 (`dev_g1_round1.json`): eta in {0.1, 0.5, 2, 8}, loss traced every 100 steps. All monotone, all finite. F = 1.0 for all eta. Median cos_score at 1e5 = 0.825 to 0.827, cos_plant = 0.976 to 0.983. Rule as written would pick eta = 8 (grid top, not bracketed).

Round 2 (`dev_g1_round2.json`): eta in {8, 32, 128, 512}, per-step loss trace. eta = 8 non-monotone on seed 3. eta = 32 non-monotone on seeds 2, 3. eta = 128 monotone on all seeds but median margin ratio -0.39 and F = 0.969: iterates do not separate; monotone by accident. eta = 512 non-monotone on seed 2.

Round 3 (`dev_g1_round3.json`): eta in {0.5, 1, 2, 4}, per-step trace. 0.5, 1, 2 monotone on all 10 seeds. eta = 4 non-monotone on seed 3.

Chosen: eta = 2.0 (see AMENDMENT 2). Tuning rounds used: 3 of 3.

All dev runs carry dirty = true in their manifests because result files were untracked at run time; code was committed. Dev results, not citable.

# UNDER-dev (n=256, T=16, d=8, dev seeds 0..9, 1e5 steps, float64 CPU, per-step loss trace; AMENDMENT 4)

Round 1 (`dev_under_round1_rho1.json`, `dev_under_round1_rho8.json`), eta in {0.5, 2, 8, 32}, tuned at rho 1 and rho 8.
- rho 1: eta 0.5, 2, 8 monotone on all seeds and give identical medians (F 0.232, M 0.673, ||p|| 4.24, SVM_plant infeasible 0/10): GD converges to the finite loss minimiser. eta 32 non-monotone on all 10 seeds.
- rho 8: all four monotone and finite, F = 1.0, M = 1.0, SVM_plant feasible 10/10; margin ratio 0.86, 0.75, 0.72, 0.72 (not degenerate).
- Rule: smallest non-monotone eta = 32, so chosen eta = 8.0. Rounds used: 1 of 3.
Dev only, manifests dirty (untracked result files). Not citable.

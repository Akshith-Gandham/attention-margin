# K3 device parity (tolerances fixed 2026-12-14 before the first parity run)

Question: do float32 GPU runs reproduce float64 CPU metrics well enough to use the desktop for exploration and sweeps?

Cells: OVER-test shape (n=48, T=24, d=96), rho in {0.25, 1, 4}, seeds 1000..1002, eta = 2.0, 1e5 steps, same data (generated in numpy float64 on the host, cast on device).
Arms: A = CPU float64 (reference, main machine), B = CPU float32 (desktop), C = GPU float32 (desktop, if CUDA context fits in free VRAM).

Pass if, for every cell and every snapshot step in {1e3, 1e4, 1e5}, arm vs reference:
- |delta M|, |delta F|, |delta F_test| <= 0.02
- |delta cos_plant|, |delta cos_score| <= 0.05 (cells where the SVM is feasible)
- |delta log(norm_p)| <= 0.1

If an arm fails: its numbers are exploration only and every headline cell is rerun on the main CPU in float64 (already the rule). Observed differences are reported whether or not they pass.

## Result (2026-12-14)
Reference: main-CPU float64 (`results/parity_cpu64.json`). Desktop CPU float32 and desktop GPU float32 vs reference: 0 tolerance violations; worst |dM|, |dF|, |dF_test|, |dcos| = 0.0; worst |dlog norm_p| = 0.0002 (cpu32), 0.0001 (gpu32). K3 not triggered at the tested cells (OVER-test shape, rho 0.25/1/4, seeds 1000-1002, 1e5 steps). Scored claims still come from main-CPU float64.

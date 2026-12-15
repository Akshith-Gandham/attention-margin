# Roadmap (synced 2026-12-15; HYPOTHESES.md is the authority)

| Stage | Item | Status | Where |
|---|---|---|---|
| 1 | G1 reproduction | **passed** | `results/g1_score.json` |
| 1 | OVER-test T1-T3, T6 | **scored**: T1 $H_{R1}$, T2 near-miss fail, T3 not testable, T6 fail | RESULTS 1, `results/over_score.json` |
| 1 | UNDER-test T4-T6 (+ `AMENDMENT 8` $\eta=2.0$ sensitivity) | **scored**: T4 pass, T5 fail ($\rho=2$ near miss), T6 pass on UNDER / fail overall | RESULTS 2, 2b, 2c, `results/under_score.json` |
| 1c | Phase diagram F1-F3 ($a=0$ at $d=400, 800$ and $\rho>0$ at $d=400$) | **scored**: F1, F2, F3a, F3b pass; 8/8 within 1.2% | RESULTS 3, 5, `results/phase_score_*.json` |
| Theory | L3 proofs (`Theorems 1-4`, `Corollaries 3.3, 4.1`) | **written** (`docs/THEORY_NOTES.md`); Sec. 1-3 second-checked, Sec. 3.3 & 4 awaiting independent audit | `docs/THEORY_NOTES.md`, AMENDMENT 13b, 14 |
| 1b | Numerical theory checks `C1`, `C1b`, `C2`, `C3` | **pre-registered, not run** (`C1` 2D norm/align, `C1b` `-2/d` check, `C2` OVER local-SVM + Vasudeva rate, `C3` UNDER GD ERM vs `Theorem 4` soft-margin CGMT) | AMENDMENT 13, 13a, 14 |
| 2B | Raw returns (`R1-R4`, `n_b` feasibility + baselines) | **scored**: R1-R4 pass (excess feasibility above Gaussian, invariant to label shuffling) | RESULTS 4, `results/stage2b_test.json` |
| 2B-abl | Range/volume mechanism ablation `R2b` | **pre-registered, not run** (return-only vs Gaussianized/shuffled range-volume vs matched-cov Gaussian) | AMENDMENT 14 |
| 2A | Frozen-embedding tasks, permutation null | planned (needs user yes for encoder download & licence check) | `docs/ENCODER_PROPOSAL.md` |
| 2D | Selectability gate (redesigned) | **re-specified, not built**: normalized margin width $\hat{\gamma}_{\mathrm{norm}}$ + $p \perp v$ orthogonal test + label-free inference gate + local-batch soft-margin gate for $d \ge T-1$ | AMENDMENT 5, 13, 14 |
| 3 | `JEPA_SVM` unit checks `K-a..K-d` & planted checks `J4`, `J5` | **pre-registered, not run**, outside Gaussian theorem; `K-d` minimal-face LP/max-entropy operationalized | `docs/JEPA_SVM.md`, AMENDMENT 6, 7, 14 |
| 2E | Time-series JEPA arm using the upgraded gate | planned (depends on Stage 2D & `K-a..K-d`) | AMENDMENT 6, 14 |
| 3 | Classical structured solvers `Q2` & primal-vs-dual cost benchmark | planned (constraint generation, Toeplitz/FFT lagged windows, JL margin projections tied to CGMT) | AMENDMENT 10, `docs/SCALE_DESIGN.md` |
| 3 | Quantum side studies (`Q1` Grover perceptron, $\le 12$-qubit VQC) | **parked / deprioritised** (Q3 tensor spectrum closed in AMENDMENT 10a) | AMENDMENT 5, 10, 10a, 13 |
| 3 | Scale tier A (frozen LLM/JEPA) & tier B (distillation) | planned (needs approvals) | `docs/SCALE_DESIGN.md` |
| end | `make reproduce` & charts completed (`965 s` on main); remaining: STOP-2 blind verification, external audit of `THEORY_NOTES.md`, ask before push | partial / pending audit | `README.md`, brief |

Priority order for remaining work (AMENDMENT 14): (1) numerical theory checks `C1`, `C1b`, `C2` (`OVER` local-SVM + Vasudeva rate), `C3` (`UNDER` GD ERM vs soft-margin CGMT); (2) `JEPA_SVM` `K-a..K-d` followed by `J4`, `J5`; (3) Stage 2B `R2b` ablation followed by Stage 2A / Stage 2D with the upgraded margin + $p \perp v$ + label-free gate; (4) `Q2` classical structured solvers and primal-vs-dual crossover; (5) external audit of `THEORY_NOTES.md` and `STOP-2` blind check. Quantum `Q1`/VQC remains parked unless explicitly requested alongside a sublinear classical baseline. Every item carries its own kill criterion.

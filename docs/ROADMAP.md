# Roadmap (consolidated 2026-12-14; HYPOTHESES.md is the authority)

| Stage | Item | Status | Where |
|---|---|---|---|
| 1 | G1 reproduction | passed | `results/g1_score.json` |
| 1 | OVER-test T1-T3, T6 | scored: T1 H_R1, T2 near-miss fail, T3 not testable, T6 fail | RESULTS 1, `results/over_score.json` |
| 1 | UNDER-test T4, T5, T6 | sweep running, eta 8.0 | AMENDMENT 4, 4a |
| 1c | Phase diagram F1-F3 (exact feasibility boundary, Cover check, semi-analytic curve) | next after UNDER scoring | AMENDMENT 1 |
| 2A | Frozen-embedding tasks, selectability test with permutation null | needs user yes for encoder download | docs/ENCODER_PROPOSAL.md |
| 2B | Raw returns (Att-SVM expected infeasible; K4) | planned | AMENDMENT 1 |
| 2D | Selectability gate, five arms | planned, predictions P1-P3 | AMENDMENT 5 |
| 2E | Time-series JEPA arm using the gate | planned, J1-J3 | AMENDMENT 6 |
| 3 | JEPA-lite synthetic port | planned, outside theorem | AMENDMENT 6, FORMAL_SETUP appendix |
| 3 | Quantum side study (simulator only) | planned, no advantage claim | AMENDMENT 5 |
| 3 | Scale tier A on frozen open LLM or JEPA checkpoint; tier B small distillation; cloud-ready shards | planned, needs approvals | docs/SCALE_DESIGN.md |
| 3 | Quantum resource counts Q1 (Grover queries for an Att-SVM perceptron); classical structured tricks Q2 (constraint generation, FFT/Toeplitz Gram, margin-preserving projection); literature check first | planned, no exponential claim | AMENDMENT 10 |
| 3 | Primal vs dual (kernel) cost benchmark with measured crossover | planned | docs/SCALE_DESIGN.md, cost map in chat 2026-12-14 |
| end | STOP-2 blind verification, charts, README, `make reproduce` timing, ask before push | pending | brief |

Order: finish UNDER scoring, then 1c, then Stage 2 (amendment before any real data), then Stage 3 items by remaining time. Every item carries its own kill criterion.

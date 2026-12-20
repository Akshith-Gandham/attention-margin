# Research disposition

| Direction | Disposition | Reason | Where |
|---|---|---|---|
| Nonzero-signal Att-SVM feasibility threshold | **Kept (core)** | Central derived result; re-measured on fresh scans (AMENDMENT 29) | `experiments/phase_transition/`, paper Sec. 3 |
| Zero-signal threshold (Cover / statistical dimension) | Condensed | Standard result; used as the rho = 0 check | paper Sec. 3 |
| Direction vs magnitude decomposition | **Kept (core)** | Preregistered, paired, fresh seeds | `experiments/concentration/` |
| Optimal concentration, three-scalar reduction, label-free rule | **Kept (core)** | Exact reduction, validated on trained vectors | `src/attnmargin/concentration.py` |
| Limit-order-book application | **Kept (application, exploratory)** | Fixed label, diagnostic and validity issues; baselines added | `experiments/order_book/` |
| Finite-dimension `-2/d` correction | Discontinued (refuted) | Check C1b refuted it | `experiments/theory_checks/check_c1b_*` |
| Soft-margin Att-SVM connection to non-convex ERM | Condensed | QP collapses where trained model does not; not a description of ERM | `THEORY_NOTES.md` Sec. 4 |
| OVER-regime local-SVM mechanism | Condensed | Checked (C2), selection fractions vary widely | `experiments/theory_checks/` |
| Stage 2A text selectability (FinBERT, MiniLM) | Archived | Not part of the central thesis; unresolved | `archive/scripts/`, `archive/docs/` |
| Stage 2B/2C returns windows | Archived | Superseded by order-book application | `archive/scripts/` |
| Stage 4 distractor / kNN gating | Archived | Side line; negative or weak | `archive/scripts/`, `archive/charts/` |
| JEPA / encoder proposals | Archived | Speculative, never tested at scale | `archive/docs/` |
| Multilayer theorems 5-12 (uncommitted, unreviewed) | Archived, unreviewed | Unverified; preserved as a patch | `archive/preserved_uncommitted/` |
| Wiki sync and old chart pipeline | Archived | Replaced by `make figures` | `archive/scripts/` |

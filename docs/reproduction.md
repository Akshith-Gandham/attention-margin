# Reproduction

Light path (minutes, no data download):

```
pip install -e ".[dev]"
make test verify figures
make rescore       # re-scores five stored sweeps; outputs must equal stored scores
```

Heavy path (hours; CPU only, 3-5 workers recommended on a 16 GB machine):

| Study | Entry point |
|---|---|
| Phase boundary scans | `experiments/phase_transition/phase_scan.py`, `phase_fit.py` |
| Direction vs magnitude | `experiments/concentration/direction_magnitude.py`, then `score_direction_magnitude.py` |
| Optimal concentration | `concentration_table.py`, `concentration_trained.py`, `score_concentration_trained.py` |
| Order book | `experiments/order_book/lob_snapshots.py` (needs Nasdaq ITCH sample days, several GB each, not redistributed), `order_book_study.py`, `score_order_book.py` |

Run experiments from a clean git worktree and write outputs under the gitignored `results/logs/`, then copy into `results/` and commit; manifests then record `dirty=false`.

Notes
* `lob_snapshots.py` reads event data and a replay library from a sibling directory outside this repository (not included); it is documented for provenance, not one-command reproduction.
* The Makefile calls the Windows virtualenv interpreter; override with `make PY=python`.
* `HYPOTHESES.md` and `THEORY_NOTES.md` are append-only logs that cite pre-restructure `scripts/NN_*.py` paths. Current locations: `scripts/08..12` -> `experiments/phase_transition/`, `17,18,...` -> `experiments/theory_checks/`, order-book scripts -> `experiments/order_book/`; the rest are under `archive/scripts/`.

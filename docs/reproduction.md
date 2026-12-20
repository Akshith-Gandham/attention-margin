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

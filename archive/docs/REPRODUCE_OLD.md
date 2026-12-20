# Reproduce the results

[Project home](../README.md) · [Experiment results](RESULTS.md) · [Claim ledger](../CLAIMS.csv)

Use Python 3.11 or newer and activate your virtual environment before running these commands from the repository root.

```sh
python -m pip install -e ".[dev]"
make PY=python test verify
```

| Target | What it runs |
| --- | --- |
| `make PY=python test` | Fast tests. Use `test-slow` for the full test suite. |
| `make PY=python verify` | Checks the claim ledger against stored result files and their manifests. |
| `make PY=python charts` | Rebuilds the figures from saved data. |
| `make PY=python rescore` | Rescores G1, OVER, UNDER, the zero-signal phase grid at dimension 400, and the F3 signal grid. Compares each result to the saved reference. |
| `make PY=python regen` | Reruns the 20-seed G1 cell and the first 20 repetitions of one zero-signal and one nonzero-signal feasibility cell. Includes the original Stage 2B evaluation when its data manifest is present. |
| `make PY=python reproduce` | Runs lint, strict type checking, the full test suite, rescoring, regeneration, claim verification, and figure generation. |

To include original Stage 2B regeneration, install the fetch extra with `python -m pip install -e ".[fetch]"`, then run `python scripts/13_fetch_data.py`. The script fetches Yahoo historical market data through `yfinance`. The data are not redistributed and the run manifests record checksums. See the [Makefile](../Makefile) and [data fetcher](../scripts/13_fetch_data.py).

The documented full run took about 16 minutes on a 20-core Windows machine with float64 CPU computation. The original million-step sweeps and full phase grids took about 19 hours on one machine. The reproduction target rescores those stored sweeps and covers the selected regeneration cells above. Later text, order-book, and depth experiments use stage-specific protocols. See the [run log](../HYPOTHESES.md), [parity checks](K3_PARITY.md), and [rerun log](../results/RERUN_LOG.md).

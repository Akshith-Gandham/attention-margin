# attention-margin

![When does attention find the signal? Token selection, noise, and the geometry of learning.](charts/cover.png)

We study how one-layer attention selects tokens as the signal weakens, and when the max-margin model (Att-SVM) predicts its behavior. The experiments span synthetic tokens, frozen text embeddings, daily returns, and order books.

[Roadmap](docs/ROADMAP.md) · [Full results](docs/RESULTS.md) · [Theory and proofs](docs/THEORY_NOTES.md) · [Preregistration and run log](HYPOTHESES.md) · [Claim ledger](CLAIMS.csv)

## What we’re pushing on next

**Stage 4a · Can a second attention layer recover the signal in text with 64 distractor tokens?** The development check found that nearby token embeddings identify distractors well, but keeping the 32 most coherent tokens recovered near-clean performance in only **2 of 6** settings. The next experiment compares two-layer self-attention against one-layer attention, mean pooling, and a parameter-matched broadcast control.

| Workstream | Next action | Done when |
| --- | --- | --- |
| **Stage 4a · Depth and distractors** | Implement SA2 and the matched broadcast control. Tune on development data, then score the three designated test cells once. | Record all three preregistered outcomes. Drop the depth-rescue direction if SA2 fails to beat one-layer attention in at least two of the three cells under the registered interval rule. [Protocol](HYPOTHESES.md#amendment-21-2026-12-17-night-stage-4-specified-step-4-0-training-free-knn-check-fixed-before-it-is-run) |
| **Stage 2A · Text selectability** | Check for a completed feasibility run. Reconcile the runner with the registered protocol and score P-S1–S3 using the Gaussian and shuffled-label controls. | Publish the full selectability score and a results-log addendum. The repository currently contains the prediction score without these checks. [Runner](scripts/33_stage2a_select.py) · [Current score](results/score_2a_noselect.json) |
| **Stage 2D · Selectability gate** | Prototype the label-free margin gate with the orthogonal-to-head diagnostic and local batch fallback. | Evaluate the gate against the registered baselines and controls. [Design](docs/ROADMAP.md#queued-work) |

## Why distractors are the next test

![At zero training label noise, adding 64 distractors shifts every attention-versus-mean-pooling log-loss gap toward mean pooling. Three clean settings favor attention and three diluted settings favor mean pooling by the 99% interval criterion.](charts/text_dilution.png)

With clean text, one-layer attention beats mean pooling in three of six settings by the 99% interval criterion. With 64 distractors, mean pooling wins in three. All four preregistered attention predictions missed. [Stage 2A score](results/score_2a_noselect.json)

![Development-set distractor detection and performance recovery. Contextual embeddings score 0.85–0.97 AUC, while the top-32 gate reaches within 0.02 log loss of clean mean pooling in two of six cells.](charts/stage4_distractors.png)

*Stage 4-0 used development sentences only. Native tokens share a source sentence and distractors come from separate sentences, which contributes to the separation.* [Scored result](results/stage4_knn_dev.json) · [Protocol and interpretation](HYPOTHESES.md#results-8-2026-12-17-stage-4-0-training-free-knn-native-versus-foreign-check-amendment-21-dev-split-only)

## What the other experiments found

### Synthetic tokens · Sharp attention can miss the signal

At low signal in the OVER setting, attention puts nearly all its weight on one training token and selects the true signal token on fresh data only 4.3% of the time, near chance. In the more constrained UNDER setting, attention stays diffuse at low signal.

![Training attention mass and fresh-data signal recovery across signal strengths in the two synthetic regimes.](charts/selection_vs_snr.png)

Blue tracks weight on the top training token. Orange tracks how often attention selects the planted token on fresh data. The shaded bands mark the observed intervals where Att-SVM feasibility changes. [Synthetic setup and results](docs/RESULTS.md#the-setup)

<details>
<summary>See the max-margin feasibility boundary</summary>

![The measured nonzero-signal feasibility thresholds closely follow the theoretical predictions.](charts/phase_boundary.png)

All eight preregistered nonzero-signal crossings were within 1.2% of prediction. [Boundary results](docs/RESULTS.md#with-signal-the-same-boundary-shifted) · [Theory](docs/THEORY_NOTES.md)

</details>

### Financial series · Predictive signal depends on the horizon

Daily-return models failed to improve on the majority or constant forecast baselines across the original study and the fresh 2025 study. Order-book forecasts show a stronger signal at short horizons. An exploratory position-aware attention arm concentrates weight on the most recent snapshots at the short horizon. [Financial results and limits](docs/RESULTS.md#raw-stock-returns-nothing-to-select)

## Run the checks

From the repository root with Python 3.11+ in an activated virtual environment:

```sh
python -m pip install -e ".[dev]"
make PY=python test verify
```

`make PY=python charts` rebuilds the figures. `make PY=python reproduce` runs the broader reproduction workflow, including rescoring stored sweeps and regenerating selected cells. [Reproduction guide](docs/REPRODUCE.md)

## Find your way around

| Looking for | Go to |
| --- | --- |
| Open questions, decision rules, and what comes after Stage 4a | [Roadmap](docs/ROADMAP.md) |
| Model, assumptions, derivations, and literature | [Formal setup](docs/FORMAL_SETUP.md) · [Theory notes](docs/THEORY_NOTES.md) · [Prior art](docs/PRIOR_ART.md) |
| Results, raw outputs, and verifiable claims | [Results guide](docs/RESULTS.md) · [Result files](results/) · [Claim ledger](CLAIMS.csv) |
| Python implementation, experiment entry points, and tests | [Package](src/attnmargin/) · [Scripts](scripts/) · [Tests](tests/) |

[MIT license](LICENSE)

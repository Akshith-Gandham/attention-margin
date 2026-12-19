# attention-margin

![When does attention find the signal? Token selection, noise, and the geometry of learning.](charts/cover.png)

We study how one-layer attention selects tokens as the signal weakens, and when the max-margin model (Att-SVM) predicts its behavior. The experiments span synthetic tokens, frozen text embeddings, daily returns, and order books.

[Roadmap](docs/ROADMAP.md) · [Full results](docs/RESULTS.md) · [Theory and proofs](docs/THEORY_NOTES.md) · [Preregistration and run log](HYPOTHESES.md) · [Claim ledger](CLAIMS.csv)

## What we’re pushing on next

[Live Sol status and current findings](docs/SOL_SPRINT_STATUS.md) · [Research priorities and ASU Sol run plan](docs/RESEARCH_SPRINT.md)

**Now: finish the registered Stage 4a held-out comparison and Stage 2A selectability score.** At the latest Sol check, 22/24 Stage 4a held-out shards and all 24 development diagnostics had completed; the final two held-out shards were running. The Stage 2A array had 3/9 tasks complete and 6 running. Both score jobs were waiting on their arrays. The diagnostic is descriptive and does not reveal the held-out results.

| Workstream | Next action | Done when |
| --- | --- | --- |
| **Stage 4a · Depth and distractors** | Let the final two held-out shards finish, then read the registered scorecard together with the already completed development diagnostic. | Record P-4a1–P-4a3 and the broadcast comparison. Keep the test split sealed until the score job finishes. [Protocol](HYPOTHESES.md#amendment-21-2026-12-17-night-stage-4-specified-step-4-0-training-free-knn-check-fixed-before-it-is-run) · [Status and diagnostic](docs/SOL_SPRINT_STATUS.md) |
| **Stage 2A · Text selectability** | Finish the running LP tasks and evaluate P-S1–P-S3 with the registered Gaussian and shuffled-label controls. | Publish the full selectability score and a results-log addendum. [Runner](scripts/33_stage2a_select.py) · [Existing attention score](results/score_2a_noselect.json) |
| **Stage 2D · Selectability gate** | Prototype the label-free margin gate with the orthogonal-to-head diagnostic and local batch fallback. | Evaluate the gate against the registered baselines and controls. [Design](docs/ROADMAP.md#queued-work) |

The latest development diagnostic found that coherent 64-token distractors increased log loss for all four model arms across all three designated settings. SA2 and the parameter-matched broadcast arm often took a larger hit than one-layer attention. This is one-seed, development-only evidence; it motivates reading the native-token interventions alongside performance, but does not change the held-out decision rule. The parallel synthetic line found that unlabeled covariance correction helps under a shared distortion, while wrong-orientation whitening can hurt and unneeded adaptation can cost accuracy. [Diagnostic table and run status](docs/SOL_SPRINT_STATUS.md) · [Six synthetic follow-ups](random%20stuff/sol-sprint/readout/)

### What the latest experiments show

![Across three development cells, coherent distractors raise loss even where native attention mass barely changes. One trained seed per cell.](charts/stage4a-diagnostic.png)

*Stage 4a diagnostic · coherent minus isolated 64-token distractors; one development seed per cell, no inferential intervals.*

![Synthetic test accuracy across no shift, rescaling, and rotation, comparing no adaptation, whitening, and whitening with paired alignment.](charts/covariance-adaptation.png)

*Synthetic covariance adaptation · four seeds per signal level. The alignment method uses four paired examples; this is not an unlabeled-only method.* [Full interpretation](docs/SOL_SPRINT_STATUS.md#synthetic-covariance-adaptation--six-follow-ups)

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

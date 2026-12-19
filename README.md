# attention-margin

![When does attention find the signal? Token selection, noise, and the geometry of learning.](charts/cover.png)

We study how one-layer attention selects tokens as the signal weakens, and when the max-margin model (Att-SVM) predicts its behavior. The experiments span synthetic tokens, frozen text embeddings, daily returns, and order books.

[Roadmap](docs/ROADMAP.md) · [Full results](docs/RESULTS.md) · [Theory and proofs](docs/THEORY_NOTES.md) · [Preregistration and run log](HYPOTHESES.md) · [Claim ledger](CLAIMS.csv)

## What we’re pushing on next

[Live Sol status and current findings](docs/SOL_SPRINT_STATUS.md) · [Research priorities and ASU Sol run plan](docs/RESEARCH_SPRINT.md)

**Now: validate the Stage 2A selectability pattern.** Score job 4615976 is complete and all LP conditions report zero errors. P-S1, P-S2 and P-S3 missed their aggregate thresholds; E0 was less selectable than E1 in all three datasets. The strongest signal is FPB's real-token feasibility excess, while E1 shows label sensitivity at batch size 256. The archived score used 100 batches per condition and its manifest records a dirty source tree. Re-scoring all nine archived shards reproduces every metric exactly; this verifies the scorer, not the underlying LP samples. The local checkout has no Stage 2A embedding cache, so a fresh LP validation remains the next step before advancing the mechanism claim. [Results and score archive](docs/RESULTS.md#fresh-returns-text-and-order-books-attention-is-not-the-bottleneck-and-not-the-fix) · [Run status](docs/SOL_SPRINT_STATUS.md)

| Workstream | Next action | Done when |
| --- | --- | --- |
| **Stage 4a · Depth and distractors** | Complete. SA2 did not beat M2 in two of three confirmatory cells at k=64; the registered depth-rescue direction is closed. | Keep the negative result and three-seed development diagnostic in the record; do not carry the depth claim into Stage 2B/C. [Score and interpretation](docs/RESULTS.md#stage-4a--coherent-block-diagnostic-and-held-out-test) · [Protocol](HYPOTHESES.md#amendment-21-2026-12-17-night-stage-4-specified-step-4-0-training-free-knn-check-fixed-before-it-is-run) |
| **Stage 2A · Text selectability** | Cleanly reproduce the large FPB real-vs-G-iso gap and E1 permutation effect at batch size 256. | Decide whether the patterns survive a clean rerun before making a mechanism claim or advancing to Stage 2D. [Score and interpretation](docs/RESULTS.md#fresh-returns-text-and-order-books-attention-is-not-the-bottleneck-and-not-the-fix) · [Runner](scripts/33_stage2a_select.py) |
| **Stage 2D · Selectability gate** | Prototype the label-free margin gate with the orthogonal-to-head diagnostic and local batch fallback. | Evaluate the gate against the registered baselines and controls. [Design](docs/ROADMAP.md#queued-work) |

The three-seed development diagnostic found that coherent 64-token distractors increased log loss for all four model arms across all three designated settings. The held-out test then missed the registered depth-rescue rule: SA2 beat M2 with a positive 99% sentence-bootstrap interval in only one of three cells. SA2 was within 0.02 of M1 in all three cells, but at k=0 it was more than 0.02 worse than M2 in all three. The broadcast means were within 0.02 of SA2 at k=64, but the wide intervals do not establish equivalence. The parallel synthetic line found that unlabeled covariance correction helps under a shared distortion, while wrong-orientation whitening can hurt and unneeded adaptation can cost accuracy. [Full Stage 4a interpretation and run status](docs/SOL_SPRINT_STATUS.md) · [Six synthetic follow-ups](random%20stuff/sol-sprint/readout/)

### What the latest experiments show

![Stage 2A batch feasibility for MiniLM and FinBERT on SST-2, PhraseBank and Twitter Finance. Curves compare real tokens with Gaussian and shuffled-label controls; static E0 appears in the MiniLM row.](charts/stage2a-selectability.png)

*Stage 2A selectability · Points show feasible-batch fractions with 99% Wilson intervals (100 batches per condition). Dashed verticals mark the registered G-iso transition batch; shaded FinBERT points at n = 384 are exploratory. The clearest real-token advantage is in PhraseBank.* [Registered verdicts and caveats](HYPOTHESES.md#results-10-2026-12-19-stage-2a-selectability-score-amendments-18-and-18a)

![Across three development cells, coherent distractors raise loss even where native attention mass barely changes. Means over three trained seeds per cell.](charts/stage4a-diagnostic.png)

*Stage 4a diagnostic · coherent minus isolated 64-token distractors; means over three development seeds per cell, no inferential intervals.*

![Held-out paired log-loss differences and intervals, with a summary of the three preregistered prediction outcomes.](charts/stage4a-test.png)

*Stage 4a held-out · positive gaps favor SA2; intervals are 99% sentence-bootstrap intervals across 10 refit seeds.*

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

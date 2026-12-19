# Parallel research queue

[Current readout](readout/) · [Sol runbook](source/docs/RESEARCH_SPRINT.md)

Live snapshot: [Sol job states, results, and next decisions](../../docs/SOL_SPRINT_STATUS.md). Stage 4a is complete and the depth-rescue direction is closed. Stage 2A selectability remains in progress.

| When | Lane | Action | Output or decision |
| --- | --- | --- | --- |
| Done | Local CPU | Train the same synthetic model with and without a coherent decoy. Sweep four cue strengths on paired clean and decoy inputs at two relation strengths. | Determine whether decoy exposure improves predictive-pair recovery, and whether a cue is necessary for the improvement. |
| Done · Stage 4a held-out | Analysis | P-4a1 missed (1/3); P-4a2 held (3/3); P-4a3 missed (0/3). Broadcast intervals are too wide to establish equivalence. | Close depth rescue under the registered rule. [Held-out results](readout/README.md#stage-4a-held-out-comparison) |
| Done · Stage 4a diagnostic | Analysis | All 24 diagnostic jobs scored; table entries average three development seeds. Coherent blocks increased loss across every model arm and setting. | Keep as mechanism evidence only; it does not override held-out outcomes. [Diagnostic](readout/README.md#stage-4a-development-diagnostics) |
| Running · Stage 2A selectability | Analysis | Four original LP jobs plus high-memory task 0 complete; two original jobs and two high-memory retries active at 03:50 UTC. Score job 4606502 follows the four remaining tasks; task 3 retry uses 16 workers after OOM at 32. Read P-S1–P-S3 jointly, including solver errors and batch sizes nearest the isotropic transition. | Advance Stage 2D only if selectability explains something useful beyond covariance-matched controls. |
| Done | Local CPU | Compare token-local, broadcast, and contextual arms at 24 and 48 tokens on paired held-out inputs. | Contextual accuracy retains an advantage under added independent distractors when the cue is strong. [Results](readout/cue-length-controls.md) |
| After the text and synthetic readouts agree | Sol GPU pilot | Test coherent distractors on one development setting. Use a simple control and a short timing pilot. | Expand to a full grid only if success survives the matched development comparison. |
| Done · Local synthetic line | Adaptation | Six follow-ups tested identity/whitening, shared distortion, calibration budget, covariance mismatch, target calibration, and frozen-model test-time adaptation. | Next test a label-free shift detector and robustness to missing or incorrect paired anchors. [Summary](../../docs/SOL_SPRINT_STATUS.md#synthetic-covariance-adaptation--six-follow-ups) |
| After both registered scorecards | Write-up | Save one table joining result, control, and verdict. Record the negative findings and explain which follow-ups are exploratory. | Convert completed runs into a short results memo and a reproducible branch of experiments. |

## Fast path when scores land

Check development, test, diagnostics, and selectability independently. A finished lane can be read immediately while the others continue.

```sh
ssh sol 'cd /scratch/$USER/attention-margin-sprint && ls -l runs/score-*.json'
```

From the repository root, render any available scorecards from a local copy of the Sol `runs` directory:

```sh
python 'random stuff/sol-sprint/make_readout.py' --runs /path/to/runs --out /path/to/rendered-readout
```

To regenerate the published figures as well, pass `--figures charts` from the repository root.

Measure the longest task in each array before estimating the next run. Start short independent CPU experiments while dependency-bound GPU work finishes. Preserve the original Stage 4a test data and hypotheses for the registered scorecard.

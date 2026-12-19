# Attention-margin Sol sprint

[Parallel research queue](NEXT.md)

[Research plan and submission commands](source/docs/RESEARCH_SPRINT.md) · [Publisher](publish_completed_run.py) · [Synthetic readout](readout/) · [Scorecard renderer](make_readout.py)

The Sol-side source snapshot is under [source](source/). The parent repository supplies existing package code and experiment helpers.

## Current run · checked 2026-12-19 01:07 UTC

| Lane | State | Remaining |
| --- | --- | --- |
| Stage 4a development, job 4588687 | Complete, 24/24 | — |
| Stage 4a diagnostic, job 4588689 | Complete, 24/24 | Score saved at `runs/score-diagnostic.json` |
| Stage 4a held-out, job 4588688 | Complete, 24/24 | Score job 4588690 complete; see `readout/stage4a-test-score.json` |
| Stage 2A selectability, job 4586434 | 4/9 complete, 5 running | Score job 4586435 is dependency-pending |

See [the current status and readout](../../docs/SOL_SPRINT_STATUS.md). These counts are a snapshot; check Sol for live state. The diagnostic is development-only and does not expose held-out outcomes.

The publisher will add the complete run under `sol-4586196/` after every submitted job reaches a terminal state. It publishes job states, scorecards, and whitelisted numeric JSONs. If a job fails, the publisher includes its state and available artifacts. The publication job runs from the submitting Mac using its existing GitHub login and needs that Mac awake, online, and able to reach Sol. It does not upload datasets, embeddings, credentials, raw logs, or per-example loss arrays. The Stage 4a depth-rescue rule has fired; do not resubmit that test. Stage 2A remains active.

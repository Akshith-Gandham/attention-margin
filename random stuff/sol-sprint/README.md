# Attention-margin Sol sprint

[Research plan and submission commands](source/docs/RESEARCH_SPRINT.md) · [Publisher](publish_completed_run.py)

The Sol-side source snapshot is under [source](source/). The parent repository supplies existing package code and experiment helpers.

The completed run will appear in `sol-4586196/` with Slurm job states, scorecards, and available numeric JSONs. If a job fails, the publisher includes the failed state and any completed artifacts. The publication job runs from the submitting Mac using its existing GitHub login and needs that Mac awake, online, and able to reach Sol. It does not upload datasets, embeddings, credentials, raw logs, or per-example loss arrays.

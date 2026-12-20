# Scale and cloud design (plan only, nothing run)

## What replacing attention in a large LLM would require
Att-SVM theory covers one layer, one head, a fixed head vector, and a single query vector, trained by GD on separable data. A production LLM has per-token queries, many heads and layers, and trained representations. Three tiers, in decreasing credibility:

| Tier | What | Verdict |
|---|---|---|
| A. Diagnostic | On a frozen open-weights model, take each head's key/query/value activations on sampled sequences and ask whether a separating selection exists (feasibility LP with the head's own queries, per sample). Report the fraction of heads/samples selectable and how it moves with sequence length and layer. | Feasible. Cost is one LP of (T-1) x d_head per sample per head; sample, do not enumerate. |
| B. Distillation | Fit a gated SVM-attention module to reproduce a trained head's output on held-out sequences, compare to the head. | Plausible as research, unproven. Needs a pre-registered fidelity metric. |
| C. Replace layers in a model being trained | A QP per query, per head, per layer, per step, differentiated through (implicit differentiation, cost about O(T d^3) per solve), no tensor-core friendly path. | Not credible at LLM scale. Not planned. Do not claim it. |

Only tier A and a small-scale B are in scope. Any README statement about LLMs is limited to what tier A measures.

## Cloud-ready engineering (no cloud used yet)
- Every job is a pure function of (config, shard id): shard = (regime, rho, seed block). Output is one JSON per shard, named by config hash, written atomically, skipped if present (idempotent, resumable after pre-emption).
- Manifest per shard already records host, device, torch version, threads, git SHA, dirty flag. Add container image digest and instance type when run in a container.
- A pinned container recipe and a lock file make the run bit-comparable to the main machine. Tolerances for float32/GPU come from the K3 parity protocol; headline numbers stay on one named machine.
- Sharding by rho and seed fits batch workers with no coordination: the parent only globs shard files and scores.
- Memory: workers hold O(n T d) data and a loss trace; cap workers by free RAM, not core count (the 16-worker kill on the main machine is the reason).
- Hard rules: nothing is launched on any cloud account, no credentials, no spend, without the user's explicit yes naming the provider, instance type, max hours and a budget cap. Results copy back with a SHA256 check.

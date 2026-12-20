# Research sprint · When does attention recover useful tokens?

[Project home](../README.md) · [Current roadmap](ROADMAP.md) · [Preregistration and run log](../HYPOTHESES.md)

**Current priority: validate the Stage 2A selectability pattern.** All Stage 4a work and Stage 2A shards are complete; score job 4615976 succeeded. P-S1–P-S3 missed overall, while the E0 static comparison held in all three datasets. The scorer used 100 batches per condition and its manifest records a dirty source tree. Re-scoring all nine saved shards exactly reproduced the archived metrics. The local checkout has no Stage 2A embedding cache, so the remaining bounded run is a clean-source validation of the FPB real-vs-G-iso excess and E1 label-permutation effect at batch 256 before selecting a mechanism follow-up. [Live status, results, and next actions](SOL_SPRINT_STATUS.md) · [Sol submission and publisher runbook](../random%20stuff/sol-sprint/)

## What to run, in order

| Priority | Work | Decision |
| --- | --- | --- |
| **Done · Stage 4a** | All shards and score jobs complete. P-4a1 missed; P-4a2 held; P-4a3 missed. | Depth rescue is closed under the registered rule. The diagnostic averages three development seeds; held-out results use 10 refit seeds. |
| **1 · Validate Stage 2A** | Cleanly rerun targeted batches for FPB real-vs-G-iso and E1 at batch 256 with permuted labels. | Determine whether the two standout patterns survive before advancing to Stage 2D. Requires the Stage 2A embedding cache on Sol; do not rerun the full shard grid. |
| **3 · Synthetic adaptation follow-up** | Test a label-free shift detector before adapting and stress paired alignment with missing, noisy, or incorrect correspondences. Reuse the interventions and paired seed design in the six completed rounds. | Determine when adaptation should be enabled and which paired-data assumptions are necessary. Keep claims limited to the constructed Gaussian task until a real embedding test is preregistered. |
| **4 · Write up and choose one transfer test** | Combine registered outcomes, negative results, and diagnostic interventions after both scorecards are available. | Choose one mechanism-driven text follow-up or synthetic-to-text transfer, not a broader model sweep. |

[Stage 4a protocol](../HYPOTHESES.md#amendment-21-2026-12-17-night-stage-4-specified-step-4-0-training-free-knn-check-fixed-before-it-is-run) · [Stage 2A protocol](../HYPOTHESES.md#amendment-18-2026-12-16-stage-2a-frozen-text-embeddings-written-before-any-download-or-code) · [Theory and numerical checks](THEORY_NOTES.md)

The registered Stage 4a grid is 6 settings × 4 arms × 6 configurations × 3 seeds = **432 development fits**, followed by **240 refits**. Those counts assume every arm is rerun. One independently retryable job per cell × arm, with the 18 development fits inside, gives 24 shards. Split by seed or configuration only if throughput measurements show that grouping causes stragglers. Select configurations and effective epoch counts on dev, then freeze the choices before test refits. [Stage 4a protocol](../HYPOTHESES.md#amendment-21-2026-12-17-night-stage-4-specified-step-4-0-training-free-knn-check-fixed-before-it-is-run)

## Most informative next experiment after the scorecards

**The coherent-block diagnostic has now been run.** It compared isolated, repeated, and coherent distractors and measured log loss, native mass, native-only performance, and the effect of masking only the final pooling step. Coherent blocks hurt all four arms in all three development cells; see the [numeric readout and limitations](SOL_SPRINT_STATUS.md). Stage 4-0’s AUC separation still has a source-coherence caveat: native tokens share a sentence while distractors mostly come from other sentences. [Stage 4-0 results](../results/stage4_knn_dev.json) · [RULER benchmark and source](https://github.com/NVIDIA/RULER) · [GSM-DC controlled distractors](https://aclanthology.org/2025.emnlp-main.674/)

**The next synthetic run should test whether adaptation can decide when to switch on.** The six covariance experiments show gains under matched distortion, harm under covariance mismatch, and cost when adapting unnecessarily. Compare an unlabeled shift detector plus gated adaptation against always-adapt and never-adapt on no-shift, rescaling, and rotation conditions. Keep target data separate from evaluation. For test-time alignment, vary the fraction and correctness of paired examples; do not treat paired anchors as unsupervised data.

- **Count versus outliers:** isolated 16 and 64 token sets, repeated distractors, and coherent 64-token blocks were measured in the completed diagnostic.
- **Selection versus prediction:** the diagnostic saved M2 log-sum-exp terms and measured native-only and final-pooling-only interventions for the contextual arms.
- **Still untested:** a bounded temperature grid and affinity-weighted mean. Run these only if the held-out scorecards leave a concrete selection question; sharpening can amplify a distractor when it already wins.

The exact identity is a measurement tool. The possible paper contribution is identifying which mechanism occurs, testing a causal intervention, and replicating it under coherent distractors and on planted data with known targets. [Chiang and Cholak on length scaling](https://aclanthology.org/2022.acl-long.527/) · [Critical inverse-temperature scaling and upper-tail accumulation, 2026 preprint](https://arxiv.org/html/2605.12697v1) · [Entmax reference code](https://github.com/deep-spin/entmax)

## How the literature changes the queue

| Line of work | What it contributes here |
| --- | --- |
| **Max-margin bias and finite-time convergence** | Tarzanagh et al. establish the hard-margin link under their assumptions. Vasudeva et al. give a reason to compare normalized GD with ordinary GD as a small follow-up on feasible planted cells. Match loss evaluations and record held-out selection alongside direction and sparsity. The most useful regime is where more convergence might only sharpen the wrong training selection. [Max-margin token selection](https://arxiv.org/abs/2306.13596) · [Finite-time rates](https://arxiv.org/abs/2402.05738) |
| **Learning dynamics and statistical limits** | Sakamoto and Sato already connect SNR, noisy-token selection, and delayed generalization. Cui et al. show a sample-size transition between positional and semantic learning in a different solvable setup. Duranthon et al. give a nearby single-location regression benchmark that distinguishes population performance from finite-sample performance. The September 2026 attention-indexed preprint models population dynamics and online SGD. Use these as comparison points for fixed-sample feature noise, held-out recovery, and feasibility. [Benign overfitting](https://proceedings.mlr.press/v267/sakamoto25a.html) · [Positional-to-semantic phase transition](https://proceedings.neurips.cc/paper_files/paper/2024/hash/3fefebc2d4e3c1c6ee9b892bd293117d-Abstract-Conference.html) · [Single-location regression](https://arxiv.org/html/2509.21936v2) · [Attention-indexed dynamics](https://arxiv.org/html/2609.03858v1) |
| **Pairwise context and depth** | Set Transformer is a close architectural reference for masked set interactions and pooling. Troiani et al. already study sharp learning thresholds for tied, low-rank deep attention. Sanford et al.’s matching tasks motivate the relational positive control. A generic depth win is less informative than a win tied to a particular token relation that neither a global score nor broadcast recovers. [Set Transformer paper](https://proceedings.mlr.press/v97/lee19d.html) · [Reference implementation](https://github.com/juho-lee/set_transformer) · [Sequence multi-index models](https://proceedings.mlr.press/v267/troiani25a.html) · [Matching and sparse averaging](https://arxiv.org/abs/2306.02896) |
| **Time-series attention** | Liang et al. motivate testing the tokenization or embedding choice. Garcia and Remy find controlled settings where two-way attention helps even at low predictive SNR. If text and synthetic controls succeed, the right transfer is a planted-event time-series experiment with varied tokenization, positional controls, and known predictive structure. Park more daily-return runs, broad LLM benchmarks, JEPA expansion, and quantum work while the mechanism is open. [Why Attention Fails](https://arxiv.org/abs/2509.20942) · [Low-SNR forecasting benchmark](https://arxiv.org/abs/2602.09869) |

This was a targeted source review. I inspected the task and method sections of the nearby regression, dynamics, and temperature-scaling preprints and used primary proceedings or author repositories for the other comparisons. Novelty and proof correctness still need independent checks.

## Preserve these checks for future runs

- **Recover the original frozen cache and provenance.** This checkout has the scored JSONs, per-example loss arrays, and recorded model/data revisions and hashes. The embedding cache itself is absent. The Sol fetch job verifies every file against the recorded manifest before rebuilding the cache. Keep model files and data off Git. [Fetcher](../scripts/27_fetch_stage2a.py) · [Embedder](../scripts/28_embed_stage2a.py)
- **Keep confirmatory access and seed accounting explicit.** The current registered runs are already in progress; do not change their test data, seeds, or thresholds. For future protocols, resolve candidate-count and tuning-budget interpretations before fitting, record split access, and retain per-seed losses so model and seed uncertainty can be checked. The archived Stage 2A loss arrays average training seeds and cannot recover seed uncertainty retrospectively. [Trainer](../scripts/32_stage2a_train.py) · [Scorer](../scripts/35_score_stage2a.py)
- **Preserve comparability in Stage 2A.** The amendments specify a ridge head, 100 batches, and a supplementary E2 size of 384. The current runner matches those defaults, so avoid redundant reruns. Audit the Gaussian and permutation controls against the exact protocol and save the real-minus-null, covariance recovery, and label permutation verdicts. Split CPU work by encoder and dataset while preserving the existing seed mapping and solver-error accounting. [Runner](../scripts/33_stage2a_select.py) · [Amendment 18a](../HYPOTHESES.md#amendment-18a-2026-12-16-stage-2a-what-was-seen-and-clarifications-before-any-scored-run)

## Sol execution plan

1. **Smoke CPU first.** In an activated environment, run the two-task array from a clean checkout. Give Slurm an absolute scratch output directory and place logs there too. These two fixed-seed synthetic jobs exercise float64 training, LP/QP solves, and manifest output without the text cache.

   ```sh
   run_dir="/scratch/$USER/attention-margin/sol-smoke"
   mkdir -p "$run_dir"
   sbatch --output="$run_dir/slurm-%A_%a.log" cloud/sol_smoke.sbatch "$run_dir"
   ```

   Locally the two seeded runs completed, with fresh-data selection of 0.0365 at SNR 0.25 and 0.9055 at SNR 4 after 1,000 steps. These are smoke checks for plumbing, with no statistical claim. Use `sacct` and the output manifests to check exit status, elapsed time, memory, and numerical results. [Sol access and transfer](https://docs.rc.asu.edu/new-user-guide/) · [Partitions and QoS](https://docs.rc.asu.edu/partitions-and-qos/) · [Slurm arrays](https://slurm.schedmd.com/job_array.html)
2. **Parallelize independent jobs.** Run Stage 2A in CPU jobs with one numerical thread per worker and workers capped by requested cores. For Stage 4a, benchmark a full development configuration on CPU and on one NVIDIA GPU using the larger FinBERT shapes. Existing text runners use CPU tensors; booking a GPU helps only after explicit device placement. When comparing numerical paths, make mask behavior, precision, and per-seed metrics part of the parity check. Use short `htc` jobs when the measured bound fits its four-hour limit and `public` when it does not. Request one GPU for the CUDA path and pin a GPU model only where parity or measured throughput requires it. [Sol resource requests](https://docs.rc.asu.edu/requesting-resources/) · [Partitions and QoS](https://docs.rc.asu.edu/partitions-and-qos/)
3. **Measure throughput and retry by shard.** Time epochs and batch loading; separate queue delay from active runtime. Keep cache and unique per-shard outputs in scratch, pin dependency versions, and archive finished scores plus manifests outside scratch. Pick array concurrency from the user’s eligible QoS and pilot resource use. Start scoring only when all expected shard IDs and seeds are present. ASU’s browser portal supports job management. Its Voyager MCP optionally supports authenticated job submission and uses the user’s allocation. [Storage and limits](https://docs.rc.asu.edu/resource-limits/) · [Sol web portal](https://docs.rc.asu.edu/web-portal/) · [Voyager MCP](https://docs.rc.asu.edu/ai/voyager-mcp/)

**Current deliverables:** complete the Stage 4a held-out score and Stage 2A selectability verdicts, then update the [status page](SOL_SPRINT_STATUS.md) and the preregistered result log. The source snapshot used for the active Sol run is clean commit `1d7e4a4`. Its scorecards and numeric outputs are copied to the repository by the [publisher](../random%20stuff/sol-sprint/publish_completed_run.py) after all submitted jobs reach terminal states.


## Stage 4a implementation conventions

The six candidates are exactly the three learning rates crossed with two weight decays, with a single cap of 40 epochs and patience 5. Select each seed's lowest dev loss and refit for the median selected epoch count. Resolve dev ties by smaller learning rate, then smaller weight decay. SA2 adds a rank-32 attention residual before M2 pooling. The broadcast arm uses the same projections but replaces each token's query with the mean query before broadcasting the shared update. Both have the same parameter count. The registered logistic comparison uses the Stage 2A distractor sampler as implemented. The new development diagnostic generates coherent blocks from four non-target sentences, and evaluates both the effect of removing foreign tokens before contextualization and the effect of masking them during final pooling.

The scorecard's primary interval is the paired 99% sentence bootstrap over seed-averaged losses, following Stage 2A. A crossed sentence-and-seed interval is reported as a sensitivity check. P-4a2 and P-4a3 use the registered 0.02 thresholds on the mean paired difference. Stage 2A's P-S1 and P-S2 use the primary batch size nearest 50% G-iso feasibility, breaking a tie by the smaller batch. E0 is compared at the corresponding E1 dimension and batch. E2 batch size 384 is exploratory. Solver errors are reported in the scorecard.

### Submitting a future full pipeline

Use a new sprint root only after the active run has completed. Place the research checkout at `$root/repo` on Sol. Submit the bootstrap, then queue preparation, selectability, synthetic controls, and the benchmarks. The Stage 4a dispatcher uses the CPU pilot and selects CUDA only when its dev loss agrees within 0.001 across the two pilot epochs and its measured runtime is lower.

```sh
root="/scratch/$USER/attention-margin-sprint"
mkdir -p "$root/logs"
bootstrap=$(sbatch --parsable --output="$root/logs/bootstrap-%j.log" "$root/repo/cloud/sol_bootstrap.sbatch" "$root")
bash "$root/repo/cloud/submit_sol_research.sh" "$root" "$bootstrap" | tee "$root/logs/submitted-jobs.txt"
cpu=$(awk '$1=="cpu" {print $2}' "$root/logs/submitted-jobs.txt")
gpu=$(awk '$1=="gpu" {print $2}' "$root/logs/submitted-jobs.txt")
sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterany:$cpu:$gpu" \
  --output="$root/logs/attn-launch-4a-%j.log" "$root/repo/cloud/sol_stage4_pipeline.sbatch" "$root"
```

The dispatcher writes child IDs to `$root/stage4-submission/jobs.txt`, and scorecards land in `$root/runs`. It holds test and diagnostic jobs behind the complete development array. The submission directory prevents accidentally scheduling a second held-out pass for the same run directory.

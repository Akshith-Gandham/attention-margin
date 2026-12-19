# Prior-art check for the Stage 4 / JEPA-SVM claims (2026-12-19)

Method: four web searches, three of them reading search-result snippets only. No paper was opened in full, so every statement below is "found in a snippet", not "verified in the paper". Nothing here is a novelty claim.

| Claim of this project | What the search found | Verdict |
|---|---|---|
| Squared loss through a softmax stalls near a wrong output; the dual / cross-entropy loss does not | Classical. Golik et al. 2013 derive the extra softmax-derivative factor in squared-error-plus-softmax and the unbounded log loss; lecture notes (Berkeley CS189) and a 2026 arXiv paper on multiclass logistic regression repeat it. | **Known.** The K-b, K-c trap result is a new instance, not a new phenomenon. |
| $\nabla L = \Sigma_p \nabla D$ (Fisher preconditioning) | Standard exponential-family identities (log-partition gradient is the mean, Hessian is the covariance). Rubacher (ICML 2026) on attention and the Fisher geometry of exponential families; MoTA (looped transformers) uses the same moment-matching identities. No source found that states the identity as the cause of squared-loss attention stalling. | **Identity known; this use not found.** Unverified. |
| Att-SVM implicit bias for the cross-entropy / decreasing-loss case | Tarzanagh et al. 2306.13596 and 2308.16898, Thrampoulidis 2402.18551 (next-token prediction). The first two analyse decreasing losses such as logistic loss. | **Known** (our dual-loss result agrees). |
| Implicit bias of squared loss for softmax-attention pooling with regression targets (vertex, interior and face limits) | Not found in the results. The searches returned the cross-entropy cases only. | **Possibly open.** A negative search result in four queries does not show the gap exists. |
| JEPA implicit bias | Littwin et al. NeurIPS 2024 (arXiv 2407.03475): deep linear models, bias toward influential features, comparison with MAE. A 2026 preprint on centroid degeneracy of squared-error latent prediction under multimodal targets. | **Different setting** (deep linear, no attention). Related, not the same claim. |

## What follows
- The K-check results (RESULTS 11) are labelled "derived and tested here", as AMENDMENT 7 requires. The dual-versus-squared contrast on its own is not a headline: it restates a classical optimisation fact in an attention-pooling setting.
- The one possibly open piece is the squared-loss limit objects for softmax attention (the case-1 to case-3 analysis in `docs/JEPA_SVM.md`), including the finite-norm shift for unequal-length support tokens. Claiming it requires reading Tarzanagh 2306.13596 Section on loss functions, Thrampoulidis 2402.18551, and Rubacher in full.

## Sources (found by search, not read in full)
- arxiv.org/abs/2306.13596, arxiv.org/abs/2308.16898, arxiv.org/abs/2402.18551
- arxiv.org/abs/2407.03475 (Littwin et al.)
- proceedings.mlr.press/v306/rubacher26a.html (Rubacher, ICML 2026)
- papers.baulab.info/papers/also/Golik-2013.pdf; people.eecs.berkeley.edu/~jrs/189/lec/18.pdf

## Update 2026-12-19 (second pass): what was actually read
Method: PDF text extracted locally (`pdftotext`) and searched by keyword for Thrampoulidis and Rubacher, with selected passages read; Tarzanagh from the cached text in `papers_cache/` by keyword; Duranthon from a fetch agent (first 40k of 196k characters verbatim, the rest as a model summary, last 56k not read). None of these is a front-to-back read, so "not found" means not found by keyword search or in the parts read.

| Paper | Verified | Not found |
|---|---|---|
| Tarzanagh et al. 2306.13596, 2308.16898 | Assumption A requires a strictly decreasing loss with bounded derivative (logistic, exponential, correlation). Squared loss is not in that class. | Any analysis of squared loss or regression targets (related-work mentions only). |
| Thrampoulidis 2402.18551 | Cross-entropy only. Linear model over fixed context embeddings, no attention. Theorem 2: GD iterates align with the max-margin direction $W^{mm}$ and the projection onto the data subspace converges to a finite $W^\star$ (equality constraints on in-support tokens, margin constraints against out-of-support tokens). A footnote says a cited regression result does not apply to NTP. | Squared loss, attention. |
| Rubacher (ICML 2026) | Bayes posterior and exponential-family duality for a single head; text says its results do not imply that standard gradient training recovers its constructions. | Implicit bias, training dynamics, squared loss versus cross-entropy, the identity $\nabla L = \Sigma_p \nabla D$. |
| Duranthon et al. 2509.21936 (ICLR 2026) | Squared loss on a real target, one softmax-attention-style predictor with separate key and value vectors, no query. Analyses the ERM in the proportional limit and shows numerically that gradient methods reach it; notes symmetric activations give zero gradient at initialisation. | Max-margin or SVM solutions, wrong-token trapping under squared loss, squared versus cross-entropy, vertex or face targets, in the parts read (last 56k characters unread). |

**Reading.** The structure of our dual-loss (face) result is the same as Thrampoulidis's Theorem 2 (finite in-support part plus a max-margin direction under equality constraints), for a linear predictor with class-specific weights; ours has a shared $p$ and token-dependent features, so it is related, not a corollary. For squared loss on a softmax-attention pooler (vertex, interior and face limits, wrong-token trapping from saturated starts), none of the four papers covers it in the parts read. That narrows the "possibly open" row of the table above; it does not close it, because the search was not exhaustive and one paper's last quarter is unread.

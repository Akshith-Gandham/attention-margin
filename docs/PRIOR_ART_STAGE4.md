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

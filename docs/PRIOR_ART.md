# Prior art (Stage 0, 2026-12-14)

Method: I read the full text (pdftotext) of the six papers named in the brief, plus Sakamoto and Sato (2409.17625) and Wu et al. (2505.17282), which web search surfaced. I read the sections on setup, theorems, assumptions and experiments, not every proof. Searches were a handful of queries; "I found none" never means "none exists".

## The max-margin attention line

| Paper | What it shows | Setting |
|---|---|---|
| Tarzanagh, Li, Zhang, Oymak, 2306.13596 (NeurIPS 2023), "Max-Margin Token Selection in Attention Mechanism" | For f(X) = v^T X^T S(Xp), GD on p (equivalently W, Lemma 1) diverges in norm and, for n = 1, converges in direction to the Att-SVM solution. For n > 1 convergence is only to a locally-optimal SVM, and only from initialisations in a cone. Regularisation path converges to the global max-margin (GMM) direction when scores are unique. | One layer, fixed linear head v, token scores gamma_it = Y_i v^T x_it, logistic/exp/correlation loss |
| Tarzanagh, Li, Thrampoulidis, Oymak, 2308.16898, "Transformers as Support Vector Machines" | W-parameterisation: min ‖W‖_F s.t. (x_opt_i - x_it)^T W z_i >= 1. (K,Q)-parameterisation: nuclear norm. Feasible for almost all data when d >= max(T-1, n) (Theorem 1). Solution has rank at most n. Regularisation-path convergence; GD convergence to locally-optimal SVM under conditions. | One layer, self- or cross-attention |
| Vasudeva, Deora, Thrampoulidis, 2402.05738 | Global convergence under near-orthogonal tokens (Assumption 1) and equal non-optimal scores (Assumption 2). GD: direction converges at O(1/log t). Normalised GD and Polyak step: O(t^-1/2). Quantifies the sparsification rate of the attention map. | Same model, W-SVM |
| Julistiono, Tarzanagh, Azizan, 2410.14581 (JMLR 2026) | Mirror descent with p-norm potential converges in direction to the l_p-norm Att-SVM. (The brief lists only two authors; the paper has three.) | Same model |
| Sheen et al. 2024, Oymak et al. 2023 | Cited by the above for the (K,Q) gradient-flow and prompt-tuning variants. Not read by me. | |

Every convergence statement is asymptotic and assumes Att-SVM is feasible and optimal tokens are well defined from a known head v.

## Closest work on SNR and token selection

- **Sakamoto and Sato, 2409.17625 (ICML 2025), "Benign Overfitting in Token Selection of Attention Mechanism".** Same one-layer model f(X; W, p) with fixed head. Data model with a class signal mu and noise sigma, label noise, SNR = ‖mu‖^2 / (sigma^2 d). Proves a phase structure: with SNR^2 = Omega(n^-1) the model does not overfit, with SNR^2 = o(n^-1) it fits label noise by memorising noise tokens yet can still generalise (benign overfitting), with a delayed-generalisation effect. Synthetic and real (image/text, last-layer) experiments. **This is the nearest prior work and it already puts SNR and token selection in one theory.** It does not measure alignment to the Att-SVM direction, does not use finance or time series, and its experiments are not a sweep over training length and sequence length with SVM feasibility.
- **Wu, Shevchenko, Oymak, Mondelli, 2505.17282, "Attention with Trained Embeddings Provably Selects Important Tokens".** Gradient-flow softmax selects label-predictive tokens and the cls embedding maximises the margin for that selection; shows it can select irrelevant tokens in general. IMDB and Yelp.

## Time series and finance

- **Liang, Zhu, Sun, 2509.20942, "Why Attention Fails".** Shows empirically that attention in PatchTST/iTransformer-style models can be replaced by mean or fixed attention with unchanged MSE, that perturbing attention barely moves MSE, and that attention on a toy event dataset looks near-uniform. Attributes this to linear patch embeddings, not to SNR or margin. Does not sweep SNR, does not measure sparsity or entropy as a function of SNR, no max-margin analysis. Their noise perturbation is applied to a trained model's logits, not to the data.
- **Garcia, Remy, 2602.09869, "Statistical benchmarking of transformer models in low signal-to-noise time-series forecasting".** Synthetic panels with known dependency structure and SNR (out-of-sample correlation with the optimal predictor from a few percent upward), bootstrapped comparison of two-way attention transformers against Lasso, boosting, MLP. A dynamic sparsification of attention (a relative threshold, K = 0.1) helps most at low correlation (significant at the lowest SNR for the lag-1 shift effect, not significant for superposed effects). Their results say sparse structure in the data-generating process plus a sparsity prior helps at low SNR. No margin theory, no Att-SVM, no real data. Their attention-pattern analysis is qualitative.
- Search for Att-SVM or max-margin token selection applied to time series or finance returned nothing relevant. One unrelated 2026 finance paper on distillation was surfaced and not read. I found no work measuring Att-SVM feasibility or alignment against SNR on financial series.

## What this project adds

1. A **measurement** of the asymptotic theory at finite training: per-run cosine to the Att-SVM solution, margin ratio, feasibility, attention entropy and top-token mass, against SNR, regularisation, step size, training length, sequence length and d/T, with seeds and bootstrap CIs, including the **regime split the theory implies**: d >= max(T-1, n) (feasible for generic data) versus d < T-1 (feasibility can fail).
2. A **discriminating design** with a rival hypothesis: attention sparsifies on the training set at any SNR (by selecting whichever token has the best score, including noise tokens) versus attention staying diffuse at low SNR. The two are separated by train top-token mass, selection of the planted token on fresh data, and alignment to two different SVMs (target = planted token vs target = theory's score-argmax token).
3. A **real-data stress test** on daily returns (and possibly limit-order-book data) of whether the Att-SVM setup is even well posed there: whether optimal tokens are defined, whether the SVM is feasible given d versus T, and what the SNR proxy is. A null result (feasibility fails because d < T-1, accuracy near chance) is an acceptable finding.

## What it does NOT add

- No new theorem. No claim that SNR causes the "attention degenerates into an MLP" observation of 2509.20942 beyond what the controlled synthetic phase diagram and controls support. That paper's own explanation (embedding) is a separate, untested rival here.
- The SNR dependence of token selection is not new (Sakamoto and Sato). My novelty claim is limited to the alignment-with-Att-SVM measurement, the feasibility regime map, and the finance probe.
- Not a trading claim.

## Cautions that shape the design

- **Feasibility is mostly a dimension condition, not an SNR condition.** Att-SVM is feasible for generic data once d >= max(T-1, n) regardless of SNR (2308.16898 Theorem 1). So the user hypothesis "the SVM stops being feasible at low SNR" is expected to fail in the overparameterised regime and may hold only when d < T-1. The pre-registration therefore splits regimes.
- **"Optimal token" is defined through the head v and the label (score = Y v^T x_t), not through a planted position.** At low SNR the score-argmax token is often a noise token. I compute both SVMs (planted target, score-argmax target) and report both.
- **The theory is asymptotic and local.** Tarzanagh et al. converge only to locally-optimal SVM from cone initialisations when n > 1; Vasudeva et al. need near-orthogonal tokens. Finite GD alignment can be slow (1/log t), so "far from converged" is the expected state, and the budget is reported.
- **Real-data tokens (lagged days) have small d and large T**, so d < T-1 is likely. Att-SVM is expected to be infeasible there; this is a prediction, not an assumption.

## Unverified

FI-2010 availability and licence: not checked yet (Stage 2). Sheen et al. and Oymak et al. read only via citations. The claims about 2409.17625 are from the abstract, introduction and Theorem 4.1 as extracted; I did not check its proofs.

---

## Literature expansion (2026-12-15, post-Stage 1c audit)

*Method:* Targeted literature verification of the conic phase-boundary formulas (`AMENDMENT 9`, `AMENDMENT 11`, `AMENDMENT 13`), `JEPA_SVM` regression/exponential-family limits, and classical sublinear optimization baselines. Citations below were verified from abstracts/published summaries; full proofs in non-cached papers were not read line-by-line.

### Conic geometry, CGMT, and separability phase transitions
- **Amelunxen, Lotz, McCoy, & Tropp (2014), *"Living on the edge: Phase transitions in convex programs with random data"*, Information and Inference (`arXiv:1303.6672`).** Introduces statistical dimension $\delta(C)$ and the approximate kinematic formula; combined with Farkas polarity ($L^\perp \cap (K^\circ \setminus \{0\}) = \emptyset$) this rigorously grounds our $\rho = 0$ threshold $\alpha_c(T) = 1/\delta(C_T^\circ)$ and its $O(\sqrt{T/d})$ transition width.
- **Candès & Sur (2020), *"The phase transition for the existence of the maximum likelihood estimate in high-dimensional logistic regression"*, Annals of Statistics (`arXiv:1804.09753`).** Establishes the binary ($T=2$) MLE existence boundary $h_{\mathrm{MLE}}$ using conic geometry and a sphere-margin compactification argument that templates our L3 proof outline for $\rho > 0$ (`AMENDMENT 13`).
- **Deng, Kammoun, & Thrampoulidis (2022), *"A Model of Double Descent for High-dimensional Binary Linear Classification"*, Information and Inference (`arXiv:1911.05822`).** Unifies *both* sides of the separability transition (finite MLE below threshold vs. max-margin SVM above threshold) in a single CGMT characterization; template for bridging our OVER and UNDER regimes.
- **Montanari, Ruan, Sohn, & Yan (2023), *"The generalization error of max-margin linear classifiers: Benign overfitting and high dimensional asymptotics in the overparametrized regime"*, Annals of Statistics (`arXiv:1911.01544`).** Exact proportional-limit formulas for max-margin norm, margin, and test error under Gaussian designs.
- **Thrampoulidis, Oymak, & Soltanolkotabi (2020), *"Theoretical Insights into Multiclass Classification: A High-dimensional Asymptotic View"*, NeurIPS 2020 (`arXiv:2011.07729`)** and **Kini & Thrampoulidis (2021), *"Phase Transitions for One-Vs-One and One-Vs-All Linear Separability in Multiclass Gaussian Mixtures"*, ICASSP 2021.** Multiclass CGMT and separability thresholds closest to multi-token comparison.
- ***"A Sharp Phase Transition for MLE Existence in Multinomial Logistic Regression"*** **(ICLR 2027 submission on OpenReview).** Derives the softmax/multinomial MLE existence threshold via a *matrix* Gaussian-distance optimization (whose dimension scales with classes). In contrast to multinomial logistic regression—where one feature vector $x_i$ is shared across $K$ class weights—fixed-query Att-SVM has $T$ independent tokens $x_{i,t}$ per sequence, so the design subspace is isotropic and reduces to the vector star-cone $C_T^\circ$ directly.

### Attention implicit bias, prompt-tuning, regression, and exponential families
- **Oymak, Rawat, Soltanolkotabi, & Thrampoulidis (2023), *"On the Role of Attention in Prompt-Tuning"*, ICML 2023 (`arXiv:2306.03435`).** Analyzes fixed-query / prompt attention in contextual mixture models (the closest theoretical architecture to our fixed-$z$ model).
- **Sheen, Chen, Wang, & Zhou (2024), *"Implicit Regularization of Gradient Flow on One-Layer Softmax Attention"* (`arXiv:2403.08699`)** and **Deora, Ghaderi, Taheri, & Thrampoulidis (2024), *"On the Optimization and Generalization of Multi-head Attention"* (`arXiv:2310.12680`).** Cover the nuclear-norm $(K, Q)$ factorization and multi-head generalizations beyond fixed-$z$ rank-1 $p$.
- **Duranthon, Marion, Boyer, Loureiro, & Zdeborová (2025), *"Statistical Advantage of Softmax Attention: Insights from Single-Location Regression"*, ICLR (`arXiv:2509.21936`)** and **Cui, Behrens, Krzakala, & Zdeborová (2024), *"A Phase Transition between Positional and Semantic Learning in a Solvable Model of Dot-Product Attention"*, NeurIPS 2024.** Replica/statistical-physics analyses of proportional-limit attention on planted single-location regression and sample-complexity phase transitions; directly relevant to non-convex softmax ERM in our infeasible UNDER regime and to `JEPA_SVM`.
- **Thrampoulidis (2024), *"Implicit Optimization Bias of Next-Token Prediction in Linear Models"*, NeurIPS 2024 (`arXiv:2402.18551`).** Proves that under soft/sparse target distributions, GD decomposes into finite log-odds matching on the in-support subspace plus a margin-maximizing direction with equality constraints on the support—the exact structural counterpart to `JEPA_SVM`'s face-SVM + max-entropy moment-matching conjecture.
- **Rubacher, *"Attention Implements the Fisher Geometry of Exponential Families"*, ICML.** Shows softmax attention computes exact exponential-family posteriors and posterior means $m(p) = \nabla A(p)$ governed by the Fisher metric $\nabla^2 A(p)$, directly explaining the preconditioning $\nabla L(p) = \nabla^2 A(p)(m(p) - y)$ in `JEPA_SVM`.
- **Nguyen, Nguyen, Ho, Bertozzi, Baraniuk, & Osher (2024), *"A Primal-Dual Framework for Transformers and Neural Networks"* (`arXiv:2406.13781`).** Interprets self-attention layers as Support Vector Regression dual expansions.

### Time series, collapse diagnostics, sparse alternatives, and optimization baselines
- **Zeng, Chen, Zhang, & Xu (2023), *"Are Transformers Effective for Time Series Forecasting?"*, AAAI 2023 (`arXiv:2205.13504`).** Motivates the linear-vs-transformer baseline debate behind `2509.20942` ("Why Attention Fails").
- **Zhai et al. (2023), *"Stabilizing Transformer Training by Preventing Attention Entropy Collapse"* (`arXiv:2303.06296`)** and **Dong, Cordonnier, & Loukas (2021), *"Attention is Not All You Need: Pure Attention Loses Rank Doubly Exponentially with Depth"*, ICML 2021 (`arXiv:2103.03404`).** Characterize entropy collapse (spectral norm bound) and depthwise token uniformity, contrasting with our single-layer OVER-regime collapse onto locally-optimal noise tokens.
- **Martins & Astudillo (2016), *"From Softmax to Sparsemax: A Sparse Model of Attention and Multi-Label Classification"*.** Sparsemax achieves exact zero weights at finite margin without requiring $\|p\| \to \infty$.
- **Clarkson, Hazan, & Woodruff (2012), *"Sublinear Optimization for Machine Learning"*, JACM** vs. **Wiebe, Kapoor, & Svore (2016), *"Quantum Perceptron Models"*, NeurIPS 2016.** Classical $\tilde{O}((n+d)/\epsilon^2)$ sublinear primal-dual linear-SVM baseline needed before claiming any Q1 Grover query advantage.

**Citation status (checked 2026-12-15 by web search of titles and arXiv ids; abstracts only).** Duranthon et al. (`arXiv:2509.21936`) exists and appeared at ICLR 2026. "Attention Implements the Fisher Geometry of Exponential Families" is confirmed as an ICML 2026 paper by **Bodie Rubacher** (`https://openreview.net/forum?id=Mzdg78Zg7l`). I could not verify a public author list, arXiv id, or direct OpenReview URL for the "Sharp Phase Transition for MLE Existence in Multinomial Logistic Regression" entry (only indexed as an anonymous double-blind submission); keep that item flagged unverified and do not cite it until located. The other arXiv ids in this section were not re-checked here.


## Barnfield, Cui and Lu, arXiv 2509.25153 (read 2026-12-20, two passes)

"High-Dimensional Analysis of Single-Layer Attention for Sparse-Token Classification." **Read verbatim:** abstract, Sections 1 to 3.4, Appendix D through about its Lemma 6 (fetched HTML, about 200k of 237k characters). **Not read:** Appendices E (linear baselines), F (Corollary 2 proof), G ("Derivation of Conjecture"), so the technique behind the capacity formulas is unknown; the main text says only "Because they involve some heuristic step, we state the result as a conjecture". Appendix D uses leave-one-out.

* Model: negatives pure Gaussian; positives carry a weak signal on a delocalized token subset (support size R); soft query; tokens are values. Training: two gradient steps set the query (Theorem 1: limit norm and cosine alignment with the signal), then ridge-regularized fit of head and bias with the query frozen.
* Results: Propositions 1 to 4 (pooled and vectorized linear, attention sufficiency theta/sqrt(2 log L) > 1, entrywise nonlinearity), Theorem 1, Lemma 1 (Gaussian-mixture representation), Theorem 2 (test error and training loss converge to deterministic limits; explicit as a 3-variable variational problem in Appendix D), Corollary 2 (ridgeless 1/alpha expansion), Conjecture 1 (capacities).
* Capacity: sup of n/d at which training loss is zero for logistic loss as the ridge goes to zero, **for the frozen query**; the readout is trained. It is not identified with a max-margin problem; Montanari et al. and Tarzanagh et al. appear only as references.
* Not found in the text read: gradient descent converging to a max-margin selector, a feasibility threshold for that problem, norm growth, optimal concentration, early stopping, implicit bias. Temperature appears as the model parameter beta only. No finance or time-series application.
* Consequence: a different object (frozen-query capacity under a heuristic derivation) from the Att-SVM feasibility threshold here. Overlap in spirit is real (a weak-signal, proportional-regime capacity for attention), so no priority is claimed, and Appendix G should be read before any novelty statement.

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

# Formal setup (Stage 0)

Definitions follow Tarzanagh et al. 2306.13596 (p-model) and 2308.16898 (W-model). Where I choose something they do not, it is marked **[mine]**.

## Model

Tokens X_i in R^{T x d}, rows x_it. Label Y_i in {-1, +1}. Query z_i in R^d. Head v in R^d, **fixed** (as in both papers' main results). Softmax S applied to a vector.

    f(X_i) = v^T X_i^T S(X_i W z_i)                      (one layer, W-parameterisation)
    L(W)   = (1/n) sum_i  ell(Y_i f(X_i)),   ell(u) = log(1 + e^-u)    (W-ERM)

Algorithm (W-GD): W(k+1) = W(k) - eta * grad L(W(k)), full batch. Optional ridge term lambda ‖W‖_F^2 / 2 for the regularisation sweep [mine, as proxy for the regularisation path; the theory uses a norm-ball constraint R].

[mine] **Query.** Base case z_i = z fixed (a [CLS]-like cross-attention query; this is the setting of Lemma 1 in 2306.13596, where W z is the p vector). Per-sample queries z_i are deferred to Stage 1b. Self-attention (z_i = x_i1) is deferred.

[mine] The (K,Q) factorisation (nuclear-norm SVM) is not used in Stage 1. W is full d x d.

## Att-SVM

Score: gamma_it = Y_i v^T x_it. Optimal token opt_i in argmax_t gamma_it (unique when scores differ). Given indices opt = (opt_i):

    W_mm(opt) = argmin_W ‖W‖_F   s.t.   (x_{i,opt_i} - x_it)^T W z_i >= 1   for all t != opt_i, i in [n]     (Att-SVM)

Feasible iff the optimal tokens are linearly separable from the rest through W z_i. 2308.16898 Theorem 1: feasible for almost all data when d >= max(T-1, n).

**Reduction used by the solver (fixed z).** The constraints depend on W only through p = W z. Write W = W_par + W_perp with W_perp z = 0. Then ‖W‖_F^2 = ‖W_par‖_F^2 + ‖W_perp‖_F^2, so the minimiser has W_perp = 0 and W_mm = p_mm z^T / ‖z‖^2, where p_mm solves the vector QP

    p_mm = argmin ‖p‖_2 / ‖z‖   s.t.  (x_{i,opt_i} - x_it)^T p >= 1.

So ‖W_mm‖_F = ‖p_mm‖ / ‖z‖ and the Frobenius cosine of any W with W_mm equals the cosine of the rank-one projection W z with p_mm *when W = w z^T*. For general W the cosine is computed in Frobenius space against W_mm directly: cos = <W, W_mm>_F / (‖W‖_F ‖W_mm‖_F). Because the gradient of L at any W is of the form g z^T (the loss depends on W only through W z), GD from W(0) = 0 or from any W(0) = w0 z^T stays in that form. I will log both cosines and a separate check that the iterate stays rank one.

The solver is a convex QP in d variables, solved with `cvxpy` (Clarabel; cross-check with OSQP/SCS on a subset). Feasibility is the solver status plus a verified margin: after solving, the achieved min constraint value must be >= 1 - 1e-6, else the instance is reported "numerically infeasible" separately from "certified infeasible" (an LP phase-1 with margin variable <= 0 and a dual-residual check).

## Data model [mine]

n sequences of T tokens in R^d. Fixed constants: sigma = 1 (noise scale), value coordinate e_1 (so v = e_1), key coordinate e_2 (so the query z = e_2 selects "marker" content).

    Y_i ~ Uniform{-1, +1}, planted position q_i ~ Uniform{1..T}, xi_it ~ N(0, I_d) iid
    x_it = xi_it                                   for t != q_i
    x_{i,q_i} = xi_{i,q_i} + a (Y_i e_1 + e_2)     (planted token)

Label depends on the planted token only: Y_i is encoded in its value coordinate; the marker a e_2 lets W z = W e_2 locate it. Noise tokens carry no label information.

- **SNR knob:** rho = a / sigma. Per-token variance explained in the value coordinate: R2 = a^2/(a^2 + sigma^2). To compare with Sakamoto and Sato's SNR = ‖mu‖^2/(sigma^2 d) with mu = a (e_1 + e_2): SNR_SS = 2 a^2 / d. Both are logged.
- **Bayes ceiling** for classification with known planted position: accuracy Phi(rho). Knowing nothing about position is lower. Reported next to every accuracy.
- Optional decoupling (Stage 1 secondary sweep): separate amplitudes a_v on e_1 and a_k on e_2.

Two target sets, both computed per run:

- **opt^plant** = (q_i). SVM_plant = Att-SVM with opt^plant. Planted token is not necessarily the score-argmax at low rho.
- **opt^score** = argmax_t Y_i v^T x_it (theory's definition, with v = e_1 known). SVM_score.

At high rho the two coincide almost surely. At low rho opt^score is often a noise token with a large e_1 entry.

## Metrics (exact definitions, frozen in HYPOTHESES.md)

Let s_it = softmax(x_i^T W z)_t on sample set D (train, or fresh test of size 2000 drawn with the same generator, new seed).

- Normalised entropy H = mean_i [ -sum_t s_it log s_it ] / log T. 1 = uniform, 0 = one-hot.
- Top-token mass M = mean_i max_t s_it.
- Planted mass P = mean_i s_{i,q_i}.
- Selection fraction F = mean_i 1[argmax_t s_it = q_i]. Chance is 1/T.
- Score-selection fraction F_score = mean_i 1[argmax_t s_it = opt^score_i].
- Cosine to SVM: cos_plant, cos_score (Frobenius, defined only when that SVM is feasible; otherwise NaN, never imputed).
- Cosine to ground truth direction: cos_true = cos(W z, e_2).
- Margin of learned solution on target opt: gamma(W; opt) = min_{i, t != opt_i} (x_{i,opt_i} - x_it)^T W z / ‖W‖_F. SVM optimum is 1/‖W_mm‖_F. Reported ratio r = gamma(W)·‖W_mm‖_F in (-inf, 1]. Negative means the learned W does not even separate.
- Feasibility: status of Att-SVM for each target, per run.
- Accuracy and loss on train and fresh test; training loss at end; ‖W‖_F; ‖grad‖/‖W‖; steps; wall time.
- **Distance from convergence:** loss relative to its start, ‖W‖_F growth over the last decade of steps, change in cosine between steps t/2 and t. Every figure caption states steps and loss.

## Stage 2 definitions that need a decision before real data (written now, fixed by dated amendment)

- Tokens: lagged daily returns/features for the last T days, d features per day (return, abs return, volume change, ...).
- Head v: the theory fixes it. Options: (a) v from a ridge fit on train, (b) learned jointly. Under (a) opt_i = argmax_t Y_i v^T x_it is defined from train labels only, so opt is computed on train and the SVM is a train-set object.
- SNR proxy: train-only out-of-fold R2 or IC of a ridge model on the same features, block-bootstrap CI. Planted-token SNR does not exist on real data and will not be claimed.
- Expectation recorded now: d is small (<= ~10) and T is 20 to 60, so d < T-1, and Att-SVM is expected to be infeasible for most samples.

## Compute plan note

Per-run cost is tiny (n*T*d ~ 1e4 to 1e5 flops per step). Seeds are vectorised with batched matmul. Exploration may use the desktop GPU in float32; softmax logits grow like ‖W‖ so float32 saturation is a risk. Headline cells are re-run on the main machine in float64 on CPU and the max difference in the metrics is recorded.

## Appendix: JEPA-lite predictor (Stage 3, outside the theorem; see HYPOTHESES AMENDMENT 6)
Context tokens x_t in R^d, frozen target embedding y, predictor f(X) = sum_t softmax(X p)_t x_t with p = W z as before, loss L = ||f(X) - y||^2 (or 1 - cos). Planted target: y = x_q + sigma-noise scaled by the same rho. Optimal token o = argmin_t ||x_t - y||; Att-SVM analogue: min ||p|| s.t. (x_o - x_t)^T p >= 1 for t != o, same QP and feasibility LP as Stage 1 (the code in `svm.py` applies unchanged). Differences from Stage 1: no label sign, no logistic loss, so no implicit-bias theorem; GD need not diverge in norm because the loss has a finite minimiser. Claims are empirical only. The frozen target encoder removes collapse and is a stated limitation.

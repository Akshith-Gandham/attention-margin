# Theory summary

Setup: tokens iid N(0,1) in R^d; one planted token per sequence carries key signal rho on axis 1 and value signal rho*y on axis 0; fixed head v = e0, fixed query z = e1; the key-query vector p is trained by full-batch GD on the logistic loss from p = 0.

1. **Feasibility threshold.** Att-SVM is feasible with high probability iff n/d < alpha_c(rho, T), where alpha_c = [min_{tau>=0} E ||Pi_{C_T^o}(g - tau(rho + xi_1 - xi_t))||^2]^{-1}. At rho = 0 it is the Gaussian statistical dimension of the cone (Cover's 2 at T = 2). *Status: derived by CGMT, proof checked internally, not refereed, verified numerically.* Full argument: `THEORY_NOTES.md` Sections 1-2.
2. **Three-scalar reduction.** Population accuracy and loss of the pooled score depend on p only through (||p||, p_key, p_val). With p_val = 0, logits are b (Z_t + kappa 1{t=1}) with b = beta ||p||, kappa = a_k cos(theta); Acc(b) = E Phi(a_v s_1 / ||s||_2).
3. **First-order criterion.** dAcc/db at b = 0 equals phi(a_v/sqrt T)(a_v/sqrt T) kappa (1 - 1/T): concentration helps to first order iff kappa > 0.
4. **Optimal scale.** Computed numerically (`src/attnmargin/concentration.py`); the median optimal scale over cells with kappa >= 0.5 is the label-free constant b0 used in the paper.

Code: `src/attnmargin/{cgmt,svm,concentration}.py`; tests in `tests/`.

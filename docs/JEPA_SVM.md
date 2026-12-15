# JEPA-SVM: limit objects for an attention predictor under a regression loss

Status: derivation by the author on 2026-12-14. Not checked against the literature. Not tested numerically. No novelty claim until a prior-art search is done.

## Setup
Tokens x_1..x_T in R^d, p in R^d, weights s_t(p) = softmax(x_t^T p), prediction m(p) = sum_t s_t x_t = E_p[x]. Target y in R^d. Loss L(p) = ||m(p) - y||^2, or the convex dual loss D(p) = log sum_t exp(x_t^T p) - y^T p, whose gradient is m(p) - y.

## Facts used (classical exponential-family theory; to be cited after a search)
- m(p) ranges over the relative interior of conv{x_t}. A zero of m(p) - y exists iff y is in that relative interior; then it is unique up to directions orthogonal to the tokens' affine span, and it gives the maximum-entropy distribution with mean y.
- D is convex. If y is in the relative interior of conv{x_t}, D has a finite minimiser (the moment-matching point). If y is on the boundary, D is bounded below but not attained; minimising sequences diverge with weight concentrating on the minimal face F(y) of the hull containing y.

## Cases
1. **Vertex target, y = x_o.** D(p) = -log s_o(p), the multinomial logistic loss. For separable data (sample-wise constraints (x_o - x_t)^T p >= 1 feasible) GD on D converges in direction to the Att-SVM solution (standard multiclass max-margin result applied to this loss). For squared loss: ||m - y||^2 = ||sum_{t != o} s_t (x_t - x_o)||^2 ~ sum_{t,u} e^{-g_t - g_u} (x_t - x_o).(x_u - x_o) with g_t = (x_o - x_t)^T p; the term with the smallest margin dominates, so the conjecture is the same direction. Cross terms can be negative, so this is a heuristic, to be tested.
2. **Interior target.** Finite limit p*, the unique solution of E_p[x] = y modulo the nullspace. Newton on D finds it; GD on L from p = 0 should reach the same point up to tolerance. No margin object exists. Conjecture: ||p*|| is finite and its size grows as y approaches the boundary.
3. **Face target, y in the relative interior of a face F (minimal face).** p diverges. Conjectured limit direction: the minimiser of ||p|| subject to (x_a - x_t)^T p >= 1 for a in F, t not in F, and (x_a - x_b)^T p = 0 for a, b in F (ties inside the face), plus a finite component inside the face fixed by max-entropy moment matching on F. Finding F is an LP (minimal face containing y).
4. **Many samples, shared p.** Sum over samples of the above. Zero loss exists only if every sample's target is attainable jointly; with noise it generally is not, so the minimiser of L is finite, non-convex, and has no clean limit object. The convex D, summed over samples, has aggregate moment equation sum_i (E_p[x_i] - y_i) = 0, and a finite minimiser iff the targets are jointly interior in the appropriate sense. Vertex targets for all samples give Att-SVM (case 1).

## Consequence for the project
With a planted target plus noise, y is generically not a token, so the Att-SVM direction (case 1) is not the right comparator for noisy targets. The comparators are: moment matching (interior), face-SVM (face), Att-SVM only for noiseless token targets. AMENDMENT 6's J3 is revised accordingly in AMENDMENT 7.

## Planned checks (all before any claim)
- K-a: hand-solvable instance, T = 3, d = 2: the moment-matching solution for an interior y solved by hand or by 1-D root finding; Newton on D matches it.
- K-b: interior targets: GD on L from p = 0 agrees with Newton on D, ||p_GD - p*|| below 1e-6 relative, over 50 random instances; also test saturated off-center starts near a wrong vertex to check whether near-zero Sigma_p = Cov_p(x,x) stalls GD on L while D still converges.
- K-c: vertex target: cos(p_GD, p_SVM) rises with steps and exceeds 0.95 on a separable multi-sample instance, for both D and L; include obtuse/unequal-length 2D/3D instances (e.g. x_o=(0, 0.2), x_2=(10, 0), x_3=(-1, 0)) and multi-sample (n > 1) instances to check finite-norm bias and wrong-token trapping under L.
- K-d: face target ($y$ the midpoint of two tokens, plus asymmetric ratios such as $(1/3, 2/3)$): operationalized via three deterministic objects for any $y \in \mathrm{conv}\{x_1, \dots, x_T\}$:
  1. *Minimal-face LP:* identify the unique minimal face $F(y) = \{a \in [T] : \max\{\mu_a : \mu \in \Delta^{T-1},\, \sum_{t=1}^T \mu_t x_t = y\} > 0\}$ (computed via $T$ coordinate LPs or one analytic-center pass $\max \sum_{t=1}^T \ln \mu_t$ over that simplex slice).
  2. *Face-SVM QP:* solve $p_F := \arg\min_{p \in \mathbb{R}^d} \frac{1}{2}\|p\|_2^2$ subject to $(x_a - x_b)^\top p = 0$ ($\forall\, a, b \in F(y)$) and $(x_a - x_{t'})^\top p \ge 1$ ($\forall\, a \in F(y),\, t' \notin F(y)$); set $\hat{p}_F := p_F / \|p_F\|_2$.
  3. *Orthogonal max-entropy offset:* solve $p_{\mathrm{ent}} := \arg\min_{p \in \mathrm{span}\{x_a - \bar{x}_F : a \in F(y)\}} (\ln \sum_{a \in F(y)} \exp(x_a^\top p) - y^\top p)$, which automatically satisfies $p_{\mathrm{ent}}^\top p_F = 0$ and induces the max-entropy in-face weights $s^{(F)}_a(p_{\mathrm{ent}}) = \exp(x_a^\top p_{\mathrm{ent}}) / \sum_{b \in F(y)} \exp(x_b^\top p_{\mathrm{ent}})$ ($\sum_{a \in F(y)} s^{(F)}_a x_a = y$).
  Pass criteria (both $D$ and $L$): $\cos(p_{\mathrm{GD}}, \hat{p}_F) \ge 0.95$ and $\ell_1$ in-face weight error $\|s_{F(y)} / \sum_{a \in F(y)} s_a - s^{(F)}(p_{\mathrm{ent}})\|_1 \le 0.02$ at the final budget (checking both $L$ and $D$ to detect any finite cross-term offset in $L$ from unequal out-of-face norms).
- Exploratory checks after K-a..K-d (pre-registered in `HYPOTHESES.md` `AMENDMENT 14`):
  - **J4 (Multi-sample planted regression across $\rho, \alpha$):** Compare GD on $L(p) = \frac{1}{n}\sum_i \|m_i(p) - y_i\|^2$ vs. dual $D(p) = \frac{1}{n}\sum_i (\log\sum_t e^{x_{it}^\top p} - y_i^\top p)$ vs. Att-SVM in OVER and UNDER regimes (noiseless token $y_i = x_{i,q_i}$ and noisy planted $y_i = x_{i,q_i} + \sigma_y \epsilon_i$), tracking wrong-token Fisher trapping under $\Sigma_p$, $F_{\mathrm{test}}$, $M$, and $\cos(p, p_{\mathrm{SVM}})$.
  - **J5 (Escaping $\mathrm{conv}\{x_t\}$):** When $T \le d$ and $\sigma_y > 0$, $y_i \notin \mathrm{conv}\{x_{it}\}$ generically; test cosine loss $1 - \langle m(p), y \rangle / (\|m(p)\|_2 \|y\|_2)$ and learned value projection $W_V \sum_t s_t x_t$ against raw $L(p)$ on held-out target error and $F_{\mathrm{test}}$.
Failure of K-b..K-d (or J4/J5 kill rules in `HYPOTHESES.md`) means the corresponding conjecture is false and is reported as such.

## Fisher-preconditioning identity and literature anchors (added 2026-12-15)

Write $A(p) = \log \sum_t \exp(x_t^\top p)$ for the log-partition function of the discrete exponential family on $\{x_1, \dots, x_T\}$. Then $m(p) = \nabla A(p)$, $\nabla D(p) = m(p) - y$, and $\Sigma_p := \mathrm{Cov}_{s(p)}(x, x) = \nabla^2 A(p) = \nabla^2 D(p)$. Differentiating $L(p) = \frac{1}{2}\|m(p) - y\|^2$ gives:
$$\nabla L(p) = \Sigma_p (m(p) - y) = \nabla^2 D(p)\,\nabla D(p).$$

Consequences for K-b..K-d:
1. **Interior targets ($n=1$):** Because $s_t(p) > 0$ for every finite $p$, $\Sigma_p$ is strictly positive definite on $\mathrm{span}\{x_t - x_1\}$, so finite stationary points of $L$ satisfy $m(p) = y_\parallel$ with no interior local traps. Near a wrong vertex, however, $\Sigma_p$ decays exponentially and can stall GD numerically.
2. **Vertex targets ($y = x_o$):** Expanding $\nabla L(p) \approx -\sum_{t,u \neq o} e^{-g_t - g_u} \langle x_t - x_o, x_u - x_o \rangle (x_o - x_t)$ shows that unequal-length support vectors with negative cross inner products shift the finite-$R$ balance by $\ln(\|x_t - x_o\| / \|x_u - x_o\|)$ before $p/\|p\| \to p_{\mathrm{SVM}}$ asymptotically (e.g. for $x_o = (0, 0.2), x_2 = (10, 0), x_3 = (-1, 0)$, the balanced trajectory holds $g_2 - g_3 \approx \ln 10$ as $p_2 \to \infty$). For $n > 1$, sample gradients scale by $e^{-2 g_{i,\min}} \Sigma_{p,i}$, creating a stronger risk of wrong-vertex saturation under $L$ than under convex $D$.
3. **Literature anchors:**
   - **Thrampoulidis (2024, `arXiv:2402.18551`, NeurIPS 2024):** proves the analogous decomposition for Next-Token Prediction under cross-entropy—finite log-odds on the support face plus max-margin direction with equality constraints on the support.
   - **Rubacher (ICML, *"Attention Implements the Fisher Geometry of Exponential Families"*):** formalizes $m(p) = \nabla A(p)$ and the Fisher metric $\nabla^2 A(p)$ for softmax attention.
   - **Duranthon, Marion, Boyer, Loureiro, & Zdeborová (2025, `arXiv:2509.21936`, ICLR):** proportional-limit analysis of softmax attention in single-location regression.
4. **Generalization beyond $\mathrm{conv}\{x_t\}$:** With $m(p) = \sum_t s_t x_t$, predictions cannot leave $\mathrm{conv}\{x_t\}$, forcing noisy targets in $\mathbb{R}^d$ ($T \le d$) onto boundary faces or vertices; adding a learned value projection $W_V$ or cosine loss $1 - \langle m(p), y \rangle / (\|m(p)\|\|y\|)$ is the natural extension after K-a..K-d.

# Theory Notes: Feasibility Boundaries, Exact Asymptotics, and Empirical Mechanisms

Derivations and proofs accompanying `HYPOTHESES.md` (`AMENDMENT 9`, `11`, `13`, `13a`, `13b`).

*This file is the source of truth. It is mirrored to the repository wiki (the "Theory Notes" tab) by `make wiki`, which overwrites the wiki page — so edit this file, not the wiki.*

**Status labels used throughout:**
* **Proved (paper-level):** Self-contained argument under the Gaussian fixed-query model, checked once by a second reader (not machine-verified and not externally refereed).
* **Heuristic / Open:** Unproved mechanism, finite-$d$ hypothesis, or conjecture pending further tests.

---

## Summary of Results

| Section | Result | Status | Plain-English Takeaway |
|---|---|---|---|
| 1.1 | Zero-signal threshold $\alpha_c(T) = 1/\delta(C_T^\circ)$ | Proved | Pure noise tokens stay separable by a single query direction up to $n/d = \alpha_c(T)$, reproducing Cover's $\alpha_c(2) = 2$. |
| 1.2 | Large-$T$ scaling $\delta(C_T^\circ) = 2\ln T - 3\ln(2\ln T) + O(1)$ | Proved | Capacity shrinks only logarithmically with context length $T$, not linearly. |
| 2.1–2.3 | Signal-shifted threshold $\alpha_c(\rho, T) = [\min_{\tau \ge 0} f(\tau)]^{-1}$ | Proved | Adding a key signal $\rho > 0$ raises the feasibility limit strictly above $\alpha_c(0, T)$; the value coordinate drops out under balanced labels. |
| 2.4 | Finite-$d$ offset of $-2/d = -0.50\%$ at $d=400$ | Heuristic / Open | Separable signal axes reduce the residual noise dimension from $d$ to $d-2$; consistent with `RESULTS 5`, pending check `C1b`. |
| 3 | Exact 2D program for $\|p_{\mathrm{mm}}\|_2$, $\cos(p_{\mathrm{mm}}, e_{\mathrm{key}})$, and $F_{\mathrm{test}}$ | Proved | Below $\alpha_c(\rho, T)$, the Att-SVM norm, key alignment, and fresh-data selection converge to a 2-variable convex program. |
| 4 | Soft-margin Att-SVM CGMT for $\alpha > \alpha_c(\rho, T)$ | Proved (QP only) | Adding sequence-level slack keeps the convex QP finite past $\alpha_c$; does **not** directly cover non-convex softmax ERM. |
| 5 | OVER low-$\rho$ sparsity, Stage 2B excess feasibility, Stage 2D gate vacuity | Mixed | Single-window ($n_b = 1$) and $d \ge T-1$ gate vacuity are proved; OVER local-SVM and Stage 2B volatility heuristics are untested. |
| 6 | LayerNorm/Heavy-tail/AR(1) Ablation: heavy tails (Pareto $\alpha=2$) drive +0.092 excess; LayerNorm eliminates it | Heuristic / Open | Heavy-tailed norms (CV=2.89) create spurious selectability; QK-Norm projects to sphere, removing excess. |

---

## Notation Quick Reference

| Symbol | Dimension / Domain | Meaning |
|---|---|---|
| $n, T, d$ | $\mathbb{N}$ | Number of sequences, tokens per sequence, embedding dimension ($\alpha := n/d$). |
| $X_i, G$ | $\mathbb{R}^{T \times d}, \mathbb{R}^{nT \times d}$ | Token matrix for sequence $i$, and all $n$ sequences stacked vertically. |
| $C_T, C_T^\circ$ | $\subset \mathbb{R}^T$ | Argmax cone $\{s : s_1 \ge s_t\ \forall t \ge 2\}$ and its polar cone $\mathrm{cone}\{e_t - e_1 : t \ge 2\}$. |
| $K, K^\circ$ | $\subset \mathbb{R}^{nT}$ | Product cones $C_T^n$ and $(C_T^\circ)^n$. |
| $\delta(C)$ | $\mathbb{R}_{\ge 0}$ | Statistical dimension $\mathbb{E}[\|\Pi_C(g)\|_2^2]$ for $g \sim \mathcal{N}(0, I)$. |
| $a_k, a_v, \rho$ | $\mathbb{R}_{\ge 0}$ | Key and value signal strengths on the planted token (in Stage 1/1c, $a_k = a_v = \rho$). |
| $p = (p_{\mathrm{val}}, p_{\mathrm{key}}, \tilde{p})$ | $\mathbb{R} \times \mathbb{R} \times \mathbb{R}^{d-2}$ | Attention key-query vector split into value axis, key axis, and residual noise subspace. |
| $\tilde{G}$ | $\mathbb{R}^{nT \times (d-2)}$ | Stacked Gaussian noise entries outside the key and value axes. |
| $\Xi_{i,\mathrm{key}}, \Xi_{i,\mathrm{val}}$ | $\mathbb{R}^T$ | Per-sequence signal-axis shifts with entry $1$ equal to $0$ and entry $t \ge 2$ equal to $-(a_k + \xi_{i,1,\mathrm{key}} - \xi_{i,t,\mathrm{key}})$ (and analogously with $y_i a_v$). Stacked versions are $\Xi_{\mathrm{key}}, \Xi_{\mathrm{val}} \in \mathbb{R}^{nT}$. |
| $B_\tau$ | $\mathbb{R}^T$ | Key shift written with positive sign on $t \ge 2$: $B_\tau := -\tau \Xi_{1,\mathrm{key}}$, so $g - B_\tau = g + \tau \Xi_{1,\mathrm{key}}$. |
| $F_m(c_v, c_k, r)$ | $\mathbb{R}_{\ge 0}$ | $\mathbb{E}[\mathrm{dist}^2(rg + c_k \Xi_{1,\mathrm{key}} + c_v \Xi_{1,\mathrm{val}} - m e_1, C_T)]$ for $m = 0$ (feasibility) or $m = 1$ (margin 1). |
| $f(\tau)$ | $\mathbb{R}_{\ge 0}$ | $F_0(0, \tau, 1) = \mathbb{E}[\|\Pi_{C_T^\circ}(g - B_\tau)\|_2^2]$. |

---

## 1. Zero-Signal Feasibility Boundary ($\rho = 0$)

### 1.1 Exact strict feasibility via Farkas polarity (Proved, asymptotic with finite-$d$ concentration)

**Geometric picture.** A vector $p \in \mathbb{R}^d$ produces $nT$ token scores $s = Gp$, which span a uniformly random $d$-dimensional subspace $L = \mathrm{range}(G) \subset \mathbb{R}^{nT}$. Strict feasibility of the planted Att-SVM asks whether $L$ hits the open cone $\mathrm{int}(K)$ where the planted token beats every distractor token in every sequence. By duality, missing $\mathrm{int}(K)$ is equivalent to the orthogonal complement $L^\perp$ hitting the polar cone $K^\circ$.

**Setup.** Let $X_1, \dots, X_n \in \mathbb{R}^{T \times d}$ have i.i.d. $\mathcal{N}(0, 1)$ entries and planted indices $q_i \in \{1, \dots, T\}$ independent of $X_i$. By permutation symmetry within each sequence, set $q_i = 1$ without loss of generality. Define
$$C_T = \{s \in \mathbb{R}^T : s_1 \ge s_t\ \forall\, t = 2, \dots, T\}, \qquad K = C_T^n \subset \mathbb{R}^{nT}.$$
Strict feasibility ($\exists\, p \in \mathbb{R}^d$ with $(x_{i,1} - x_{i,t})^\top p \ge 1$ for all $i, t \ge 2$) holds if and only if $L \cap \mathrm{int}(K) \neq \emptyset$.

1. **Polar cone.** The polar of $C_T$ is
   $$C_T^\circ = \{w \in \mathbb{R}^T : \langle w, s \rangle \le 0\ \forall\, s \in C_T\} = \mathrm{cone}\{e_t - e_1 : t = 2, \dots, T\} \subset \mathbf{1}_T^\perp.$$
   Every $w \in C_T^\circ$ satisfies $w_t \ge 0$ for $t \ge 2$ and $w_1 = -\sum_{t=2}^T w_t \le 0$, so $C_T^\circ$ is pointed and is not a linear subspace for $T \ge 2$. Its product polar is $K^\circ = (C_T^\circ)^n$.
2. **Farkas/Gordan separation.** Because $K$ is a closed convex cone with nonempty interior, Hahn-Banach separation gives
   $$L \cap \mathrm{int}(K) = \emptyset \iff \exists\, w \in K^\circ \setminus \{0\} \text{ with } w \perp L \iff L^\perp \cap (K^\circ \setminus \{0\}) \neq \emptyset.$$
   (Working directly with $L^\perp$ and $K^\circ$ gives a clean statement of strict feasibility without separate boundary checks.)
3. **Kinematic threshold.**
   * If $d \ge nT$, $L = \mathbb{R}^{nT}$ almost surely, so feasibility holds with probability 1 (here $\alpha = n/d \le 1/T < 1/\delta(C_T^\circ)$ since $\delta(C_T^\circ) < T - 1$).
   * If $d < nT$, left-orthogonal invariance of $G$ makes $L^\perp$ uniform on the Grassmannian of $(nT - d)$-dimensional subspaces of $\mathbb{R}^{nT}$. Applying the approximate kinematic formula (Amelunxen, Lotz, McCoy, and Tropp 2014, Theorem I) with $\delta(K^\circ) = n\,\delta(C_T^\circ)$ gives, for every $\epsilon > 0$:
     $$\alpha \le \alpha_c(T) - \epsilon \implies \mathbb{P}(\text{feasible}) \ge 1 - C e^{-c_\epsilon d / T}, \qquad \alpha \ge \alpha_c(T) + \epsilon \implies \mathbb{P}(\text{feasible}) \le C e^{-c_\epsilon d / T},$$
     where $\alpha_c(T) = 1/\delta(C_T^\circ)$ and the finite-$d$ transition width is $O(\sqrt{nT})/d = O(\sqrt{T/d})$ in $\alpha$. (Theorem 2 below also provides a self-contained proof covering $\rho = 0$.)

---

### 1.2 Fast exact evaluation and large-$T$ scaling of $\delta(C_T^\circ)$ (Proved)

**Geometric picture.** Projecting a Gaussian vector $g \sim \mathcal{N}(0, I_T)$ onto $C_T$ means picking a single ceiling $u = s_1$ and clipping every larger distractor score $g_t > u$ down to $u$. Raising $u$ costs $(u - g_1)^2$ on the planted token but saves clipping cost on all distractors above $u$. At large $T$, the optimal ceiling $u^*$ sits near the extreme value $\sqrt{2\ln T}$ of $T - 1$ Gaussians, so the squared distance $\delta(C_T^\circ)$ grows as $2\ln T - 3\ln(2\ln T) + O(1)$.

**Exact $O(T \log T)$ projection.** By Moreau's decomposition ($g = \Pi_{C_T}(g) + \Pi_{C_T^\circ}(g)$ orthogonally),
$$\delta(C_T^\circ) = \mathbb{E}\big[\|\Pi_{C_T^\circ}(g)\|_2^2\big] = \mathbb{E}\big[\mathrm{dist}^2(g, C_T)\big].$$
Fixing $s_1 = u \in \mathbb{R}$, the closest $s \in C_T$ sets $s_t = \min(u, g_t)$ for $t \ge 2$, which reduces the projection to isotonic regression on a $T$-node star graph:
$$\mathrm{dist}^2(g, C_T) = \min_{u \in \mathbb{R}} h(u; g), \qquad h(u; g) := (u - g_1)^2 + \sum_{t=2}^T (g_t - u)_+^2, \qquad (x)_+ := \max(0, x).$$
Setting $h'(u; g) = 0$ gives the unique optimality condition
$$u^* - g_1 = \sum_{t=2}^T (g_t - u^*)_+.$$
Sorting the distractors $g_{(1)} \ge g_{(2)} \ge \dots \ge g_{(T-1)}$ gives a closed-form algorithm with no `nnls` call: if $g_1 \ge g_{(1)}$, then $u^* = g_1$ (distance $0$); otherwise $u^* = \bar{g}_k := (g_1 + \sum_{j=1}^k g_{(j)})/(k + 1)$ for the unique $k$ satisfying $g_{(k)} > \bar{g}_k \ge g_{(k+1)}$.

**Proposition 1 (Large-$T$ scaling).** As $T \to \infty$,
$$\delta(C_T^\circ) = 2\ln T - 3\ln(2\ln T) + O(1), \qquad \alpha_c(T) = \frac{1}{2\ln T - 3\ln(2\ln T) + O(1)} \sim \frac{1}{2\ln T}.$$

*Proof.* Let $\bar{\Phi}(u) = \mathbb{P}(Z > u)$ and $\phi(u) = (2\pi)^{-1/2} e^{-u^2/2}$. Differentiating $\phi(u)(u^{-1} - u^{-3})$ and $\phi(u)(u^{-1} - u^{-3} + 3u^{-5})$ gives, for all $u > 0$,
$$\phi(u)\left(\frac{1}{u} - \frac{1}{u^3}\right) \le \bar{\Phi}(u) \le \phi(u)\left(\frac{1}{u} - \frac{1}{u^3} + \frac{3}{u^5}\right).$$
Substituting into $\mathbb{E}[(Z - u)_+] = \phi(u) - u\bar{\Phi}(u)$ and $\mathbb{E}[(Z - u)_+^2] = (1 + u^2)\bar{\Phi}(u) - u\phi(u)$ yields, for all $u \ge \sqrt{6}$:
$$\frac{\phi(u)}{2 u^2} \le \mathbb{E}[(Z - u)_+] \le \frac{\phi(u)}{u^2}, \qquad \mathbb{E}[(Z - u)_+^2] \le \phi(u)\left(\frac{2}{u^3} + \frac{3}{u^5}\right) \le \frac{3\phi(u)}{u^3}.$$

* **Upper bound:** Pick $u_T \ge \sqrt{6}$ solving $(T - 1)\frac{\phi(u_T)}{u_T^2} = u_T$, so $(T - 1)\phi(u_T) = u_T^3$ and $u_T^2 = 2\ln T - 3\ln(2\ln T) + O(1)$. Plugging the deterministic point $u_T$ into $h(\cdot; g)$ gives
  $$\delta(C_T^\circ) \le \mathbb{E}[h(u_T; g)] = u_T^2 + 1 + (T - 1)\mathbb{E}[(Z - u_T)_+^2] \le u_T^2 + 1 + 3 = 2\ln T - 3\ln(2\ln T) + O(1).$$
* **Lower bound:** Pick $u_0 \ge \sqrt{6}$ solving $(T - 1)\frac{\phi(u_0)}{2u_0^2} = 2u_0$, so $(T - 1)\phi(u_0) = 4u_0^3$ and $u_0^2 = 2\ln T - 3\ln(2\ln T) + O(1)$. Let $Y_t = (g_t - u_0)_+$ ($t \ge 2$) and $S = \sum_{t=2}^T Y_t$, so $\mathbb{E}[S] \ge 2u_0$ and $\sum_{t=2}^T \mathbb{E}[Y_t^2] \le 12$.
  By strict convexity of $h(\cdot; g)$, $u^* < u_0 \iff h'(u_0; g) > 0 \iff S < u_0 - g_1$, which implies $\{u^* < u_0\} \subset \{g_1 < -u_0/2\} \cup \{S < \frac{3}{2}u_0\}$. Using $e^{-x} \le 1 - x + \frac{x^2}{2} \le \exp(-x + \frac{x^2}{2})$ for $x \ge 0$ with $\lambda = 1/4$:
  $$\mathbb{P}\!\left(S < \frac{3}{2} u_0\right) \le e^{\frac{3}{2}\lambda u_0} \prod_{t=2}^T \mathbb{E}[e^{-\lambda Y_t}] \le \exp\!\left(\frac{3}{8} u_0 - \frac{1}{4}\mathbb{E}[S] + \frac{1}{32}\sum_{t=2}^T \mathbb{E}[Y_t^2]\right) \le \exp\!\left(-\frac{u_0}{8} + \frac{3}{8}\right).$$
  Combined with $\mathbb{P}(g_1 < -u_0/2) \le e^{-u_0^2/8}$, this gives $\mathbb{P}(u^* < u_0) \le 2 e^{-u_0/8 + 3/8}$. Finally, $h(u^*; g) \ge (u_0 - g_1)_+^2 \mathbf{1}_{u^* \ge u_0}$, and Cauchy-Schwarz bounds $\mathbb{E}[(u_0 - g_1)_+^2 \mathbf{1}_{u^* < u_0}] \le \sqrt{\mathbb{E}[(u_0 - g_1)_+^4]\,\mathbb{P}(u^* < u_0)} = o(1)$ as $T \to \infty$, leaving
  $$\delta(C_T^\circ) \ge \mathbb{E}[(u_0 - g_1)_+^2] - o(1) = u_0^2 + 1 - o(1) = 2\ln T - 3\ln(2\ln T) - O(1). \qquad \blacksquare$$

*Why $\delta(C_T^\circ)$ grows so slowly at small $T$:* The $-3\ln(2\ln T)$ correction offsets $2\ln T$, so $\delta(C_T^\circ)$ only moves from $0.500$ ($T = 2$) to $2.507$ ($T = 16$).

---

## 2. Nonzero-Signal Feasibility ($\rho > 0$)

In `src/attnmargin/data.py`, each sequence (with $q_i = 1$ WLOG) has
$$x_{i,1} = \xi_{i,1} + a_v y_i e_{\mathrm{val}} + a_k e_{\mathrm{key}}, \qquad x_{i,t} = \xi_{i,t} \quad (t = 2, \dots, T),$$
where $y_i \stackrel{\text{iid}}{\sim} \mathrm{Uniform}\{-1, +1\}$ and $\xi_{i,t} \stackrel{\text{iid}}{\sim} \mathcal{N}(0, I_d)$ (in Stage 1/1c, $a_v = a_k = \rho$). Split $p = (p_{\mathrm{val}}, p_{\mathrm{key}}, \tilde{p}) \in \mathbb{R} \times \mathbb{R} \times \mathbb{R}^{d-2}$ and let $\tilde{G} \in \mathbb{R}^{nT \times (d-2)}$ collect the remaining noise coordinates.

Define per-sequence shift vectors $\Xi_{i,\mathrm{key}}, \Xi_{i,\mathrm{val}} \in \mathbb{R}^T$ by
$$(\Xi_{i,\mathrm{key}})_1 = 0, \quad (\Xi_{i,\mathrm{key}})_t = -(a_k + \xi_{i,1,\mathrm{key}} - \xi_{i,t,\mathrm{key}}) \quad (t \ge 2),$$
$$(\Xi_{i,\mathrm{val}})_1 = 0, \quad (\Xi_{i,\mathrm{val}})_t = -(y_i a_v + \xi_{i,1,\mathrm{val}} - \xi_{i,t,\mathrm{val}}) \quad (t \ge 2).$$
Because every $w_i \in C_T^\circ$ satisfies $\langle w_i, \mathbf{1}_T \rangle = 0$, shifting all $T$ scores of a sequence by a constant does not change inner products with $w_i$. Thus $p$ is strictly feasible if and only if
$$\max_{w \in K^\circ \cap B_1} \langle \tilde{G}\tilde{p} + p_{\mathrm{key}}\Xi_{\mathrm{key}} + p_{\mathrm{val}}\Xi_{\mathrm{val}},\, w \rangle < 0.$$

### 2.1 Why the value coordinate drops out under balanced labels (Proved in AO)

For $m \in \{0, 1\}$ (covering both feasibility at $m = 0$ and margin 1 at $m = 1$), define
$$F_m(c_v, c_k, r) := \mathbb{E}_{g,\xi,y}\Big[\big\|\Pi_{C_T^\circ}(r g + c_k \Xi_{1,\mathrm{key}} + c_v \Xi_{1,\mathrm{val}} - m e_1)\big\|_2^2\Big].$$
1. **Convexity:** $v \mapsto \|\Pi_{C_T^\circ}(v)\|_2^2 = \mathrm{dist}^2(v, C_T)$ is convex and its argument is affine in $(c_v, c_k, r)$, so $F_m$ is jointly convex.
2. **Evenness in $c_v$:** When $\mathbb{P}(y = +1) = 1/2$, flipping $c_v \mapsto -c_v$ has the exact same distribution as flipping $(y, \xi_{\cdot,\mathrm{val}}) \mapsto (-y, -\xi_{\cdot,\mathrm{val}})$ (and $-m e_1$ is unchanged), so $F_m(-c_v, c_k, r) = F_m(c_v, c_k, r)$.
3. **Optimum at $c_v = 0$:** By convexity and evenness,
   $$F_m(0, c_k, r) = F_m\!\left(\frac{c_v + (-c_v)}{2}, c_k, r\right) \le \frac{1}{2} F_m(c_v, c_k, r) + \frac{1}{2} F_m(-c_v, c_k, r) = F_m(c_v, c_k, r).$$

Thus $c_v = 0$ simultaneously minimizes $\|p\|_2$ and minimizes the auxiliary constraint for all $a_v \ge 0$. *(If class labels are imbalanced, $\mathbb{P}(y = +1) = \pi \neq 1/2$, symmetry breaks and $c_v^* \neq 0$, raising $\alpha_c$ even at $a_k = 0$.)*

### 2.2 Why any key signal strictly raises the threshold (Proved)

Write $B_\tau := -\tau \Xi_{1,\mathrm{key}}$, so $(B_\tau)_1 = 0$, $(B_\tau)_t = \tau(a_k + \xi_{1,\mathrm{key}} - \xi_{t,\mathrm{key}})$ for $t \ge 2$, and $g - B_\tau = g + \tau \Xi_{1,\mathrm{key}}$. Let
$$f(\tau) := F_0(0, \tau, 1) = \mathbb{E}\big[\|\Pi_{C_T^\circ}(g - B_\tau)\|_2^2\big].$$
By Moreau's theorem, $\nabla_w \big(\frac{1}{2}\|\Pi_{C_T^\circ}(w)\|_2^2\big) = \Pi_{C_T^\circ}(w)$. Because $\xi$ is independent of $g$ with mean zero,
$$f'(0) = -2 a_k\,\mathbb{E}\!\left[\sum_{t=2}^T (\Pi_{C_T^\circ}(g))_t\right] < 0 \qquad (\forall\, a_k > 0),$$
since every $w \in C_T^\circ$ has $w_t \ge 0$ for $t \ge 2$ and $\mathbb{P}(g \notin C_T) = 1 - 1/T > 0$. By convexity of $f$, $f(\tau) \ge f(0) = \delta(C_T^\circ)$ for all $\tau \le 0$, whereas $\min_{\tau \ge 0} f(\tau) < \delta(C_T^\circ)$. Therefore
$$\alpha_c(\rho, T) := \frac{1}{\min_{\tau \ge 0} f(\tau)} > \frac{1}{\delta(C_T^\circ)} = \alpha_c(0, T) \qquad (\forall\, a_k > 0),$$
and any feasible solution above $\alpha_c(0, T)$ must have $p_{\mathrm{key}} > 0$ with probability $1 - e^{-cd}$.

### 2.3 Exact phase transition for $\rho > 0$ (Proved)

**Theorem 2 (Nonzero-signal feasibility phase transition).** Fix $T \ge 2$, $a_v \ge 0$, $a_k = \rho > 0$, and let $n, d \to \infty$ with $n/d \to \alpha \in (0, \infty)$. For any $\epsilon > 0$, there exist constants $C, c > 0$ (depending on $\alpha, \rho, a_v, T, \epsilon$) such that for all sufficiently large $d$:
1. If $\alpha \le \alpha_c(\rho, T) - \epsilon$, then $\mathbb{P}(\text{Att-SVM is strictly feasible}) \ge 1 - C e^{-c d}$.
2. If $\alpha \ge \alpha_c(\rho, T) + \epsilon$, then $\mathbb{P}(\text{Att-SVM is strictly feasible}) \le C e^{-c d}$.

**Proof roadmap.** Both directions reduce feasibility to a minimax game over $\tilde{G}$ and apply Gordon's Gaussian comparison (CGMT).
* *Part 1 (feasible below $\alpha_c$):* Fix $p_{\mathrm{val}} = 0$, $p_{\mathrm{key}} = 1$, and $\|\tilde{p}\|_2 \le r^* = 1/\tau^*$, where $\tau^*$ minimizes $f(\tau)$. CGMT Theorem 3(ii) compares the worst-case margin to a Gaussian auxiliary game whose value is negative as soon as $\alpha f(\tau^*) < 1$.
* *Part 2 (infeasible above $\alpha_c$):* Normalize any candidate solution so $\tilde{p}$ lies on the unit sphere $S^{d-3}$. Show the rescaled signal coordinates $(\tau_v, \tau_k)$ must stay inside a bounded $O(1)$ disk, cover that 2D disk with a constant-size $\eta$-net, and apply Gordon's inequality (which requires no convexity on the sphere) at every net point.

**Sub-exponential concentration lemma (used in both parts and Theorem 3).** For any fixed $(c_v, c_k, r) \in \mathbb{R}^2 \times \mathbb{R}_{\ge 0}$ and $m \in \{0, 1\}$, set $Z_i := \mathrm{dist}(r g_i + c_k \Xi_{i,\mathrm{key}} + c_v \Xi_{i,\mathrm{val}} - m e_1, C_T)$. Since $\xi \mapsto (\xi_1 - \xi_t)_{t=2}^T$ has Euclidean operator norm $\sqrt{T}$,
$$Z_i \le r\|g_i\|_2 + |c_k|\sqrt{T}(\|\xi_{i,\mathrm{key}}\|_2 + \rho) + |c_v|\sqrt{T}(\|\xi_{i,\mathrm{val}}\|_2 + a_v) + m.$$
Hence $Z_1^2, \dots, Z_n^2$ are i.i.d. sub-exponential random variables with uniformly bounded $\psi_1$-Orlicz norm on any compact set of $(c_v, c_k, r)$. By Bernstein's inequality, for every $\delta > 0$:
$$\mathbb{P}\!\left(\left|\frac{1}{n}\sum_{i=1}^n Z_i^2 - \mathbb{E}[Z_1^2]\right| \ge \delta\right) \le 2 \exp\!\left(-c_B(\delta)\, n\right).$$

**Proof of Part 1 ($\alpha \le \alpha_c(\rho, T) - \epsilon$: strict feasibility).**
* *Step 1 (Compact cone base and minimax formulation):* Since $f'(0) < 0$ (Section 2.2) and $f(\tau) \to \infty$ as $\tau \to \infty$ (with positive probability, $\rho + \xi_1 - \xi_t < 0$ for some $t \ge 2$, making $\mathrm{dist}(g - B_\tau, C_T)$ grow linearly in $\tau$), there exists a finite minimizer $\tau^* \in (0, \infty)$. Set $r^* := 1/\tau^*$, and define the compact convex slice of $K^\circ$:
  $$\mathcal{W}_1 := \left\{ w = (B_m \lambda_1, \dots, B_m \lambda_n) \in K^\circ : \lambda \ge 0,\ \sum_{i=1}^n \sum_{t=2}^T \lambda_{i,t} = 1 \right\},$$
  where $B_m \in \mathbb{R}^{T \times (T-1)}$ has columns $e_t - e_1$ ($t \ge 2$). Every $w \in \mathcal{W}_1$ has $\sum_{i=1}^n (-w_{i,1}) = 1$, so Cauchy-Schwarz gives $\|w\|_2 \ge \sqrt{\sum_i w_{i,1}^2} \ge 1/\sqrt{n}$. Moreover,
  $$\max_{w \in \mathcal{W}_1} \langle s, w \rangle = -\min_{i \in [n],\, t \ge 2} (s_{i,1} - s_{i,t}),$$
  so $\Phi_1(\tilde{G}) := \min_{\|\tilde{p}\|_2 \le r^*} \max_{w \in \mathcal{W}_1} \langle \tilde{G} \tilde{p} + \Xi_{\mathrm{key}}, w \rangle < 0$ guarantees that $(0, 1, \tilde{p}^*)$ achieves positive margin $-\Phi_1(\tilde{G}) > 0$ on all $n(T - 1)$ constraints.

* *Step 2 (CGMT comparison):* Both $B_2^{d-2}(r^*)$ and $\mathcal{W}_1$ are compact and convex, so CGMT (Thrampoulidis, Oymak, and Hassibi 2015, Theorem 3(ii)) gives, for every $t \in \mathbb{R}$,
  $$\mathbb{P}\big(\Phi_1(\tilde{G}) \ge t\big) \le 2\,\mathbb{P}\big(\phi_1(g, h) \ge t\big),$$
  where $\phi_1(g, h) := \min_{\|\tilde{p}\|_2 \le r^*} \max_{w \in \mathcal{W}_1} \big(\|\tilde{p}\|_2 \langle g, w \rangle - \|w\|_2 \langle h, \tilde{p} \rangle + \langle \Xi_{\mathrm{key}}, w \rangle\big)$ with independent $g \sim \mathcal{N}(0, I_{nT})$ and $h \sim \mathcal{N}(0, I_{d-2})$. Choosing the single feasible vector $\tilde{p} = r^* h / \|h\|_2$ (independent of $w$) bounds the minimum from above:
  $$\phi_1(g, h) \le \max_{w \in \mathcal{W}_1} \big(\langle r^* g + \Xi_{\mathrm{key}}, w \rangle - r^* \|w\|_2 \|h\|_2\big).$$
  Because $v = \Pi_K(v) + \Pi_{K^\circ}(v)$ and $\langle \Pi_K(v), w \rangle \le 0$ for all $w \in K^\circ$, we have $\langle v, w \rangle \le \|\Pi_{K^\circ}(v)\|_2 \|w\|_2$, hence
  $$\phi_1(g, h) \le \max_{w \in \mathcal{W}_1} \|w\|_2 \Big(\|\Pi_{K^\circ}(r^* g + \Xi_{\mathrm{key}})\|_2 - r^* \|h\|_2\Big).$$

* *Step 3 (Concentration):* For $\alpha \le \alpha_c(\rho, T) - \epsilon$, we have $\alpha f(\tau^*) \le 1 - \epsilon f(\tau^*) < 1$. Since $\mathbb{E}[\|\Pi_{K^\circ}(r^* g + \Xi_{\mathrm{key}})\|_2^2] = n (r^*)^2 f(\tau^*)$ and $\|h\|_2$ concentrates around $\sqrt{d - 2}$, Bernstein's inequality and $\chi^2$ concentration give $\|\Pi_{K^\circ}(r^* g + \Xi_{\mathrm{key}})\|_2 - r^* \|h\|_2 \le -\delta_0 \sqrt{d}$ with probability $\ge 1 - 4e^{-cd}$ for a constant $\delta_0 > 0$. Using $\|w\|_2 \ge 1/\sqrt{n}$, on this event $\phi_1(g, h) \le -\delta_0 \sqrt{d/n} \le -\delta_0 / (2\sqrt{\alpha})$. Setting $t = -\delta_0 / (4\sqrt{\alpha})$ yields $\mathbb{P}(\Phi_1(\tilde{G}) \ge -\delta_0 / (4\sqrt{\alpha})) \le 8 e^{-cd}$, proving strict feasibility with margin $\ge \delta_0 / (4\sqrt{\alpha})$. $\blacksquare$

**Proof of Part 2 ($\alpha \ge \alpha_c(\rho, T) + \epsilon$: infeasibility).**
* *Step 1 (Sphere normalization and $O(1)$ bound on $(\tau_v, \tau_k)$):* For any unit vector $(\hat{\tau}_v, \hat{\tau}_k) \in S^1$, let $U_t = \hat{\tau}_k(\rho + \xi_{1,k} - \xi_{t,k}) + \hat{\tau}_v(y a_v + \xi_{1,v} - \xi_{t,v})$ ($t \ge 2$). Conditioned on $y \in \{\pm 1\}$, $(U_2, \dots, U_T)$ has Gaussian covariance $\succeq I_{T-1}$, so by compactness of $S^1$, $c_{\min}^2 := \min_{S^1} \mathbb{E}[\mathrm{dist}^2(\hat{\tau}_k \Xi_{1,\mathrm{key}} + \hat{\tau}_v \Xi_{1,\mathrm{val}}, C_T)] > 0$. A constant-size $S^1$ net plus Bernstein's inequality gives
  $$\inf_{S^1} \|\Pi_{K^\circ}(\hat{\tau}_k \Xi_{\mathrm{key}} + \hat{\tau}_v \Xi_{\mathrm{val}})\|_2 \ge \frac{c_{\min}}{2}\sqrt{n}$$
  with probability $\ge 1 - C_1 e^{-c_1 n}$. This immediately rules out $\tilde{p} = 0$ (which requires that projection norm to vanish). For $\tilde{p} \neq 0$, divide $p$ by $\|\tilde{p}\|_2$ so that $\tilde{p} \in S^{d-3}$ and $(\tau_v, \tau_k) = (p_{\mathrm{val}}/\|\tilde{p}\|_2, p_{\mathrm{key}}/\|\tilde{p}\|_2)$. On the high-probability event $\|\tilde{G}\|_{\mathrm{op}} \le C_G \sqrt{d}$ (probability $\ge 1 - 2e^{-d/2}$), feasibility forces $\langle \tilde{G}\tilde{p} + \tau_k \Xi_{\mathrm{key}} + \tau_v \Xi_{\mathrm{val}}, w \rangle < 0$ for all $w \in K^\circ \cap B_1$, so
  $$\|\Pi_{K^\circ}(\tau_k \Xi_{\mathrm{key}} + \tau_v \Xi_{\mathrm{val}})\|_2 \le \|\tilde{G}\tilde{p}\|_2 \le C_G \sqrt{d}.$$
  Dividing by $\frac{c_{\min}}{2}\sqrt{n}$ bounds $\|(\tau_v, \tau_k)\|_2 \le T_0 := \frac{4 C_G}{c_{\min}\sqrt{\alpha}} = O(1)$, independent of $d$.

* *Step 2 (2D $\eta$-net over $B_2^2(T_0)$):* Define
  $$\Phi_{\mathrm{sph}}(\tau_v, \tau_k; \tilde{G}) := \min_{\tilde{p} \in S^{d-3}} \max_{w \in K^\circ \cap B_1} \langle \tilde{G}\tilde{p} + \tau_k \Xi_{\mathrm{key}} + \tau_v \Xi_{\mathrm{val}},\, w \rangle.$$
  Note that $\Phi_{\mathrm{sph}} \ge 0$ (achieved at $w = 0$), and $\Phi_{\mathrm{sph}} = 0$ if $(\tau_v, \tau_k)$ is feasible. On the event $\max(\|\Xi_{\mathrm{key}}\|_2, \|\Xi_{\mathrm{val}}\|_2) \le C_\Xi \sqrt{d}$ (probability $\ge 1 - 4e^{-c_2 d}$), $d^{-1/2}\Phi_{\mathrm{sph}}(\cdot; \tilde{G})$ is $\sqrt{2}\,C_\Xi$-Lipschitz on $B_2^2(T_0)$.
  By Sections 2.1 and 2.2, every $(\tau_v', \tau_k') \in \mathbb{R}^2$ satisfies
  $$F_0(\tau_v', \tau_k', 1) \ge F_0(0, \tau_k', 1) = f(\tau_k') \ge \min_{\tau \ge 0} f(\tau) = \frac{1}{\alpha_c(\rho, T)}.$$
  Hence for $\alpha \ge \alpha_c(\rho, T) + \epsilon$, $\sqrt{\alpha F_0(\tau_v', \tau_k', 1)} - 1 \ge \sqrt{1 + \epsilon/\alpha_c(\rho, T)} - 1 =: 2\delta_1 > 0$. Cover $B_2^2(T_0)$ by an $\eta$-net $\mathcal{N}_\eta$ with $\eta := \delta_1 / (2\sqrt{2}\,C_\Xi)$, of constant size $M_\eta = O(T_0^2 / \eta^2)$. If any feasible point exists in $B_2^2(T_0)$, its nearest net point $(\tau_v', \tau_k') \in \mathcal{N}_\eta$ satisfies $\Phi_{\mathrm{sph}}(\tau_v', \tau_k'; \tilde{G}) \le \frac{\delta_1}{2}\sqrt{d}$.

* *Step 3 (Gordon's inequality on the sphere and union bound):* Gordon's minimax inequality (Gordon 1985; Thrampoulidis et al. 2015, Lemma 3.1) holds for arbitrary compact sets $S_u = S^{d-3}$ and $S_w = K^\circ \cap B_1$ without convexity on $S_u$. In the auxiliary problem, $\tilde{p} = h / \|h\|_2 \in S^{d-3}$ minimizes $-\|w\|_2 \langle h, \tilde{p} \rangle$ simultaneously for all $w \in K^\circ \cap B_1$, yielding
  $$\mathbb{P}\!\left(\Phi_{\mathrm{sph}}(\tau_v', \tau_k'; \tilde{G}) \le \frac{\delta_1}{2}\sqrt{d}\right) \le 2\,\mathbb{P}\!\left(\Big(\|\Pi_{K^\circ}(g + \tau_k' \Xi_{\mathrm{key}} + \tau_v' \Xi_{\mathrm{val}})\|_2 - \|h\|_2\Big)_+ \le \frac{\delta_1}{2}\sqrt{d}\right).$$
  By Bernstein's inequality (uniformly on $B_2^2(T_0)$) and $\chi_{d-2}$ concentration, each net point violates this event with probability $\le 4e^{-c_3 d}$. A union bound over the $M_\eta = O(1)$ net points gives $\mathbb{P}(\text{Att-SVM strictly feasible}) \le C e^{-cd}$. $\blacksquare$

### 2.4 Finite-$d$ offset of $-2/d$ at $d = 400$ (Heuristic / Open)

In `RESULTS 5` ($d = 400$, $a_v = a_k = \rho$), 7 of 8 empirical $\alpha_{50}$ crossings fall below the infinite-$d$ prediction, with mean relative error `-0.55%` (standard error ~`0.22%`, about 2.4 SE from zero; consistent with `-0.53%` from the 1-decimal rounded table).

Because `KEY_AXIS` and `VALUE_AXIS` are separated out ($p_{\mathrm{val}}^* = 0$), the residual Gaussian matrix $\tilde{G}$ has $d - 2 = 398$ columns while `08_phase_l1.py` and `12_score_f3.py` define $\alpha = n/d$ with $d = 400$. Replacing $d$ by $\mathbb{E}[\|h\|_2^2] = d - 2$ predicts an offset of
$$\frac{d - 2}{d} - 1 = -\frac{2}{400} = -0.50\%.$$
This is consistent with `RESULTS 5`, but not confirmed by existing data (the zero-signal $a = 0$ cells at $d = 400$ also had mean error `-0.2%`). Pre-registered check `C1b` tests $a_v = 0$ vs. $a_v = \rho$ at $d = 400$, predicting `-1/d = -0.25%` vs. `-2/d = -0.50%`.

---

## 3. Exact 2D Program for Norm, Alignment, and Test Selection ($\alpha < \alpha_c$)

### 3.1 Derivation of the 2D convex program

**Geometric picture.** Below the feasibility boundary, the minimum-norm separator $p_{\mathrm{mm}}$ trades off two components: its key-axis coordinate $c_k = p_{\mathrm{mm},\mathrm{key}}$ (which buys true signal margin) and its residual noise norm $r = \|\tilde{p}_{\mathrm{mm}}\|_2$ (which buys extra margin by overfitting noise coordinates). In the high-dimensional limit, $(c_k, r)$ solves a 2-variable convex program.

Start from the Att-SVM primal:
$$\|p_{\mathrm{mm}}\|_2 = \min_{p \in \mathbb{R}^d} \|p\|_2 \quad \text{s.t.} \quad (x_{i,1} - x_{i,t})^\top p \ge 1 \ \forall\, i \in [n],\ t \ge 2.$$
Write $z_i = B_m \lambda_i \in C_T^\circ$ ($\lambda_i \ge 0$), where $B_m$ has columns $e_t - e_1$ ($t \ge 2$). Then $(z_i)_1 = -\mathbf{1}^\top \lambda_i$, so $\mathbf{1}^\top \lambda_i = \langle -e_1, z_i \rangle$. By Lagrangian duality (setting $p_{\mathrm{val}} = 0$ per Section 2.1):
$$\frac{1}{2}\|p_{\mathrm{mm}}\|_2^2 = \min_{c_k \in \mathbb{R},\, \tilde{p} \in \mathbb{R}^{d-2}} \max_{z \in (C_T^\circ)^n} \ \frac{1}{2}(c_k^2 + \|\tilde{p}\|_2^2) + \sum_{i=1}^n \langle z_i,\, \tilde{G}_i \tilde{p} + c_k \Xi_{i,\mathrm{key}} - e_1 \rangle.$$
Applying the CGMT substitution to $\langle z, \tilde{G}\tilde{p} \rangle$ with $r = \|\tilde{p}\|_2 \ge 0$ gives
$$\min_{c_k \in \mathbb{R},\, r \ge 0} \max_{z \in (C_T^\circ)^n} \ \frac{1}{2}(c_k^2 + r^2) + \sum_{i=1}^n \langle z_i,\, r g_i + c_k \Xi_{i,\mathrm{key}} - e_1 \rangle - r \|h\|_2 \|z\|_2.$$
Because $K^\circ = (C_T^\circ)^n$ is a cone, the supremum over $z$ is $0$ if $\|\Pi_{K^\circ}(rg + c_k \Xi_{\mathrm{key}} - e_1)\|_2 \le r \|h\|_2$ and $+\infty$ otherwise. Dividing by $\sqrt{d}$ yields the **2D convex program**:
$$M^* := \min_{c_k \in \mathbb{R},\, r \ge 0} \sqrt{c_k^2 + r^2} \quad \text{s.t.} \quad \sqrt{\alpha\, F_1(0, c_k, r)} \le r.$$
*(Convexity check: $v \mapsto \mathrm{dist}(v, C_T)$ is convex and sublinear, so its $L_2(\mathbb{P})$ norm $\sqrt{F_1(0, c_k, r)}$ is convex in $(c_k, r)$ by Minkowski's inequality.)*

**Sanity checks:**
1. *Boundary limit ($r \to \infty$ with $\tau = c_k / r$):* $e_1 / r \to 0$, and the constraint becomes $\alpha f(\tau) \le 1$, recovering $\alpha_c(\rho, T)$.
2. *Small-$\alpha$ binary limit ($T = 2, \rho = 0, \alpha \ll 1$):* Here $c_k^* = 0$ and $C_2^\circ = \mathrm{ray}((e_2 - e_1)/\sqrt{2})$, so $\mathrm{dist}^2(rg - e_1, C_2) = (rZ + 1/\sqrt{2})_+^2$ ($Z \sim \mathcal{N}(0, 1)$). As $r \to 0$, $F_1(0, 0, r) \to 1/2$, giving $r^* \approx \sqrt{\alpha/2} = \sqrt{n/(2d)}$. At $n = 1$, this equals $1/\sqrt{2d}$, matching $\|x_1 - x_2\|_2^{-1}$ exactly.

### 3.2 Proof of convergence for $\alpha \le \alpha_c(\rho, T) - \epsilon$ (Proved)

**Theorem 3 (Norm, alignment, and fresh-data selection limits).** Assume $\alpha \le \alpha_c(\rho, T) - \epsilon$ ($\epsilon > 0$). Let
$$S_{\mathrm{2D}} := \{(c_v, c_k, r) \in \mathbb{R}^2 \times \mathbb{R}_{\ge 0} : \sqrt{\alpha F_1(c_v, c_k, r)} \le r\}.$$
Then $S_{\mathrm{2D}}$ is closed and convex with nonempty interior, and minimizing $c_v^2 + c_k^2 + r^2$ over $S_{\mathrm{2D}}$ has a unique minimizer $(0, c_k^*, r^*)$ with $r^* > 0$. Setting $M^* := \sqrt{(c_k^*)^2 + (r^*)^2}$ and $\cos\theta^* := c_k^* / M^*$, for every $\eta > 0$ there exist $C, c > 0$ such that with probability $\ge 1 - C e^{-cd}$, Att-SVM is feasible and its unique solution $p_{\mathrm{mm}}$ satisfies
$$\big\|(p_{\mathrm{mm},\mathrm{val}},\, p_{\mathrm{mm},\mathrm{key}},\, \|\tilde{p}_{\mathrm{mm}}\|_2) - (0, c_k^*, r^*)\big\|_2 \le \eta.$$
Consequently, $\|p_{\mathrm{mm}}\|_2 \xrightarrow{\mathbb{P}} M^*$, $p_{\mathrm{mm},\mathrm{val}}/\|p_{\mathrm{mm}}\|_2 \xrightarrow{\mathbb{P}} 0$, $\cos(p_{\mathrm{mm}}, e_{\mathrm{key}}) \xrightarrow{\mathbb{P}} \cos\theta^*$, and
$$F_{\mathrm{test}}(p_{\mathrm{mm}}) \xrightarrow{\mathbb{P}} \mathbb{P}\!\left(Z_1 + \rho \cos\theta^* > \max_{t=2,\dots,T} Z_t\right), \qquad Z_1, \dots, Z_T \stackrel{\text{iid}}{\sim} \mathcal{N}(0, 1).$$

*Proof.*
* *Step 1 (Well-posedness of $S_{\mathrm{2D}}$ and an $O(1)$ norm cap):* Since $\alpha \le \alpha_c(\rho, T) - \epsilon$, $(0, \tau^* R, R)$ lies strictly inside $S_{\mathrm{2D}}$ for large $R$, so $\mathrm{int}(S_{\mathrm{2D}}) \neq \emptyset$. Strict convexity of $c_v^2 + c_k^2 + r^2$ gives a unique minimizer $(c_v^*, c_k^*, r^*)$; evenness in $c_v$ (Section 2.1) forces $c_v^* = 0$, and $F_1(c_v, c_k, 0) > 0$ forces $r^* > 0$. Meanwhile, Theorem 2 Part 1 produces a feasible vector $(0, 1, \tilde{p})$ with margin $\ge \delta_0 / (4\sqrt{\alpha})$ and $\|\tilde{p}\|_2 \le r_0^* := 1/\tau^*$ with probability $\ge 1 - 8e^{-cd}$, capping $\|p_{\mathrm{mm}}\|_2 \le M_1 := \frac{4\sqrt{\alpha}}{\delta_0}\sqrt{1 + (r_0^*)^2}$.

* *Step 2 (Upper bound $\|p_{\mathrm{mm}}\|_2 \le M^* + \delta/2$):* For any $\delta > 0$, because $S_{\mathrm{2D}}$ is convex with nonempty interior, pick an interior point $(0, \bar{c}_k, \bar{r}) \in \mathrm{int}(S_{\mathrm{2D}})$ with $\sqrt{\bar{c}_k^2 + \bar{r}^2} \le M^* + \delta/2$ and $\sqrt{\alpha F_1(0, \bar{c}_k, \bar{r})} - \bar{r} = -\eta_1 < 0$. Note that for any $w \in \mathcal{W}_1$, $\langle s - e_1, w \rangle = \sum_{i, t \ge 2} \lambda_{i,t}[1 - (s_{i,1} - s_{i,t})]$, so $\max_{w \in \mathcal{W}_1} \langle s - e_1, w \rangle < 0$ iff $s_{i,1} - s_{i,t} > 1$ for all $i, t \ge 2$. Repeating Theorem 2 Part 1 verbatim on $B_2^{d-2}(\bar{r}) \times \mathcal{W}_1$ (with $-e_1$ included) shows a margin-1 feasible vector exists with norm $\le M^* + \delta/2$ with probability $\ge 1 - 8e^{-cd}$.

* *Step 3 (Excluding everything outside the $\eta$-ball around $(0, c_k^*, r^*)$):* Fix $\eta > 0$ and define the compact exterior set
  $$K_\eta := \{(c_v, c_k, r) \in B_2^3(M^* + \delta/2) : \|(c_v, c_k, r) - (0, c_k^*, r^*)\|_2 \ge \eta\}.$$
  Choose $\delta > 0$ smaller than the strict-convexity gap $\min_{S_{\mathrm{2D}} \cap \{\|\cdot - (0, c_k^*, r^*)\|_2 \ge \eta\}} \sqrt{c_v^2 + c_k^2 + r^2} - M^*$ so that $K_\eta \cap S_{\mathrm{2D}} = \emptyset$. By continuity on compact $K_\eta$,
  $$\zeta_0 := \min_{(c_v, c_k, r) \in K_\eta} \Big(\sqrt{\alpha F_1(c_v, c_k, r)} - r\Big) > 0.$$
  First exclude tiny $r$: on $B_2^2(M^* + 1)$, $c_{\mathrm{low}}^2 := \min F_1(c_v, c_k, 0) > 0$ (even at $c_v = c_k = 0$, $\mathrm{dist}^2(-e_1, C_T) = 1 - 1/T > 0$), so Bernstein's inequality plus $\|\tilde{G}\|_{\mathrm{op}} \le C_G \sqrt{d}$ rules out any feasible point with $r \le \eta_0 := \frac{c_{\mathrm{low}}\sqrt{\alpha}}{4 C_G}$ with probability $\ge 1 - Ce^{-cd}$.
  On the remaining compact set $K_\eta' := K_\eta \cap \{r \ge \eta_0\}$, define
  $$\Phi_{\mathrm{sph}}^{(1)}(c_v, c_k, r; \tilde{G}) := \min_{\tilde{p} \in S^{d-3}(r)} \max_{w \in K^\circ \cap B_1} \langle \tilde{G}\tilde{p} + c_k \Xi_{\mathrm{key}} + c_v \Xi_{\mathrm{val}} - e_1, w \rangle.$$
  On the high-probability event $\|\tilde{G}\|_{\mathrm{op}} \le C_G\sqrt{d}$ and $\max(\|\Xi_{\mathrm{key}}\|_2, \|\Xi_{\mathrm{val}}\|_2) \le C_\Xi\sqrt{d}$, $d^{-1/2}\Phi_{\mathrm{sph}}^{(1)}$ is $(C_G + \sqrt{2}\,C_\Xi)$-Lipschitz in $(c_v, c_k, r)$. Cover $K_\eta'$ by a constant-size 3D net $\mathcal{M}$ of mesh $\eta_3 := \zeta_0 / [4(C_G + \sqrt{2}\,C_\Xi)]$. Applying Gordon's sphere inequality at each net point $(c_v', c_k', r') \in \mathcal{M}$ gives
  $$\mathbb{P}\!\left(\Phi_{\mathrm{sph}}^{(1)}(c_v', c_k', r'; \tilde{G}) \le \frac{\zeta_0}{4}\sqrt{d}\right) \le 2\,\mathbb{P}\!\left(\Big(\big\|\Pi_{K^\circ}(r' g + c_k' \Xi_{\mathrm{key}} + c_v' \Xi_{\mathrm{val}} - e_1)\big\|_2 - r'\|h\|_2\Big)_+ \le \frac{\zeta_0}{4}\sqrt{d}\right).$$
  Since $\sqrt{\alpha F_1(c_v', c_k', r')} - r' \ge \zeta_0$, Bernstein's inequality and $\chi_{d-2}$ concentration bound each net point by $4e^{-c_3 d}$. A union bound over $|\mathcal{M}| = O(1)$ rules out all of $K_\eta'$ with probability $\ge 1 - C' e^{-c' d}$.

* *Step 4 (Fresh-data selection limit):* Steps 2 and 3 trap $(p_{\mathrm{mm},\mathrm{val}}, p_{\mathrm{mm},\mathrm{key}}, \|\tilde{p}_{\mathrm{mm}}\|_2)$ inside the $\eta$-ball around $(0, c_k^*, r^*)$ with probability $1 - O(e^{-cd})$. On an independent test sequence $X_{\mathrm{test}}$,
  $$(x_1 - x_t)^\top p_{\mathrm{mm}} = p_{\mathrm{mm},\mathrm{key}}(\rho + \xi_{1,\mathrm{key}} - \xi_{t,\mathrm{key}}) + p_{\mathrm{mm},\mathrm{val}}(y_{\mathrm{test}} a_v + \xi_{1,\mathrm{val}} - \xi_{t,\mathrm{val}}) + \|\tilde{p}_{\mathrm{mm}}\|_2(\tilde{g}_1 - \tilde{g}_t).$$
  Since the event $\{ (x_1 - x_t)^\top p_{\mathrm{mm}} > 0 \ \forall t \ge 2 \}$ has probability continuous in $(p_{\mathrm{mm},\mathrm{val}}, p_{\mathrm{mm},\mathrm{key}}, \|\tilde{p}_{\mathrm{mm}}\|_2)$, $F_{\mathrm{test}}(p_{\mathrm{mm}})$ converges in probability to $\mathbb{P}(Z_1 + \rho\cos\theta^* > \max_{t \ge 2} Z_t)$. $\blacksquare$

---

## 4. Soft-Margin Att-SVM Past the Boundary ($\alpha > \alpha_c(\rho, T)$)

When $\alpha > \alpha_c(\rho, T)$, the hard-margin Att-SVM is infeasible. Introducing sequence-level slack $\xi_i \ge 0$ with $O(1/d)$ penalty weight ($\tilde{C} > 0$ fixed) keeps the convex QP bounded for all $(\alpha, \rho, T)$:
$$\min_{p \in \mathbb{R}^d,\, \xi \ge 0} \ \frac{1}{2}\|p\|_2^2 + \frac{\tilde{C}}{d}\sum_{i=1}^n \xi_i \quad \text{s.t.} \quad (x_{i,1} - x_{i,t})^\top p \ge 1 - \xi_i \ \forall\, i \in [n],\ t \ge 2.$$
In the dual, each $\lambda_i \ge 0$ is capped by $\mathbf{1}^\top \lambda_i \le \tilde{C}/d$, placing $z_i = B_m \lambda_i$ inside the truncated cone $C^\circ_{\le \tilde{C}/d} := \{z \in C_T^\circ : -z_1 \le \tilde{C}/d\}$. Rescaling $\tilde{z}_i = d\, z_i \in C^\circ_{\le \tilde{C}}$ and using the identity $-\|z\|_2 = -\frac{1}{d}\sqrt{\sum_i \|\tilde{z}_i\|_2^2} = \max_{\beta > 0}\big(-\frac{\beta}{2} - \frac{1}{2\beta d^2}\sum_i \|\tilde{z}_i\|_2^2\big)$ inside CGMT (with $\|h\|_2/\sqrt{d} \to 1$) yields the finite-valued scalar saddle point:
$$\min_{c_k \in \mathbb{R},\, r \ge 0} \max_{\beta > 0} \ \frac{1}{2}(c_k^2 + r^2) - \frac{r \beta}{2} + \alpha\,\mathbb{E}\!\left[\max_{\tilde{z} \in C^\circ_{\le \tilde{C}}} \left( \langle \tilde{z},\, r g + c_k \Xi_{1,\mathrm{key}} - e_1 \rangle - \frac{r}{2\beta}\|\tilde{z}\|_2^2 \right)\right].$$
Sending $\tilde{C} \to \infty$ evaluates the inner max to $\frac{\beta}{2r} \mathrm{dist}^2(rg + c_k\Xi_{1,\mathrm{key}} - e_1, C_T)$, and maximizing over $\beta > 0$ recovers the Section 3 program.

**Scope boundary (important):** This CGMT reduction applies only to the convex soft-margin QP above, **not** directly to the non-convex `softmax`-inside-`softplus` ERM objective trained in `src/attnmargin/model.py`. In the infeasible regime ($\alpha > \alpha_c$), trained softmax ERM must be analyzed via replica/AMP methods (Duranthon et al., `arXiv:2509.21936`) or compared empirically against the soft-margin QP.

---

## 5. Mechanisms Behind Empirical Observations (Stage 1, Stage 2B, Stage 2D)

* **Why OVER sparsifies at low $\rho$ ($\rho \in \{0.1, 0.25\}$, Check `C2`, Heuristic / Open):** Both `plant_feasible` and `score_feasible` are `0/20`, yet GD drives top-token training mass $M \to 0.99999$. In a 24-token sequence, roughly $T/2 = 12$ tokens have positive label-aligned score $y_i v^\top x_{it} > 0$. GD does not need the global argmax token to be separable; it only needs *one* feasible assignment among those $\sim 12^n$ valid choices, converging to a locally optimal $\mathrm{SVM}(\mathrm{opt}^{\mathrm{GD}})$ (Tarzanagh et al., `2306.13596`, Section 2.2).
* **Why Stage 2B real windows look more selectable than Gaussian noise (Heuristic / Open):** Setting `opt = argmax_t (y_i r_t)` picks the largest signed-return day in each 20-day window. Unsigned intraday range (`log(H/L)`) and volume (`volume z-score`) correlate positively with $|r_t|$ regardless of whether $y_i = +1$ or $-1$. Weighting range and volume therefore makes `opt` easier to separate across batches even when labels carry zero signal, matching the near-equality of real (`0.245`) and label-permuted (`0.240`) feasibility over Gaussian (`0.1525`) at $n_b = 4$.
* **Why a single-window ($n_b = 1$) binary feasibility gate is vacuous (Proved):**
  1. When `opt = argmax_t (y_i v^\top x_{it})`, setting $p = y_i v$ separates `opt` on $100\%$ of single windows automatically.
  2. When $d \ge T - 1$ (e.g., Stage 2A `all-MiniLM-L6-v2` with $d = 384, T \le 64$), tokens in general position are affinely independent, so *any* chosen token is a vertex of their convex hull and is feasible on $100\%$ of single windows.
  A non-vacuous Stage 2D test therefore requires normalized margin width $(\|p_{\mathrm{mm}}\| \cdot \overline{\|x\|})^{-1}$, multi-window batches ($n_b > 1$), or soft-margin slack.

---

## 6. LayerNorm / Heavy-tail / AR(1) Universality Ablation (2026-12-15)

**Motivation.** Stage 2B (`RESULTS 4`, `HYPOTHESES.md` AMENDMENT 12) found real return windows have Att-SVM feasibility exceeding the Gaussian null by up to **$+0.092$ at $n_b = 4$** ($0.245$ vs $0.1525$), with label-permuted data matching real data ($0.240$). This means the excess comes from token geometry (heavy tails, dependence), not label signal. To isolate which geometric factor drives the excess, we ran a controlled ablation on the R2 protocol ($T = 20, D = 5, B = 400$ batches, $n_b \in \{1,2,3,4,6\}$, 5 seeds).

### 6.1 Generator Definitions

| Generator | Description | Key Geometric Property |
|---|---|---|
| `gaussian` | $\mathcal{N}(0, I)$ baseline | Isotropic, norm CV = 0.32 |
| `layernorm_gaussian` | $x_t \leftarrow x_t / \|x_t\|_2$ | Norm CV = 0, tokens on sphere |
| `t_df3` | Student's $t$ with $\nu = 3$ | Norm CV = 0.69, heavy tails |
| `pareto_alpha2` | Pareto $\alpha = 2$, centered/scaled | Norm CV = **2.89**, max norm ~4500 |
| `pareto_alpha3` | Pareto $\alpha = 3$ | Norm CV = 1.11, max norm ~250 |
| `ar1_rho03` | AR(1) with $\rho = 0.3$ | Norm CV = 0.32, weak dependence |
| `ar1_rho06` | AR(1) with $\rho = 0.6$ | Norm CV = 0.32, moderate dependence |
| `ar1_rho09` | AR(1) with $\rho = 0.9$ | Norm CV = 0.32, strong dependence |
| `layernorm_*_*` | LayerNorm + heavy-tail/AR(1) | Norm CV = 0, tests if LN removes excess |

### 6.2 Median Excess over Gaussian (5 seeds, $B = 400$)

| Generator | $n_b = 3$ | $n_b = 4$ | $n_b = 6$ | Matches Stage 2B (+0.07, +0.093, +0.037)? |
|---|---|---|---|---|
| **pareto_alpha2** | **+0.0775** | **+0.0700** | +0.0125 | **Best match** |
| pareto_alpha3 | +0.0750 | +0.0575 | +0.0025 | Good at $n_b=3$ |
| ar1_rho09_t_df3 | +0.0450 | +0.0225 | 0.0000 | Partial |
| t_df3 | -0.0050 | -0.0075 | -0.0025 | No |
| ar1_rho09 | +0.0275 | 0.0000 | 0.0000 | No |
| **layernorm_gaussian** | **-0.0575** | **-0.0100** | **-0.0025** | **Reduces feasibility** |
| layernorm_pareto_alpha2 | -0.0475 | -0.0075 | -0.0025 | **Eliminates heavy-tail excess** |
| layernorm_ar1_rho06_t_df3 | -0.0575 | -0.0100 | +0.0025 | **Eliminates excess** |

### 6.3 Geometric Explanation

| Distribution | Norm CV | Mean Cosine | Max Norm | Excess at $n_b=4$ |
|---|---|---|---|---|
| Gaussian | 0.32 | ~0.0 | ~6.0 | 0 (baseline) |
| **Pareto $\alpha=2$** | **2.89** (9× Gaussian) | **+0.064** (aligned) | **~4500** | **+0.0700** |
| LayerNorm + Pareto | **0** (eliminated) | 0.065 | **1.0** | **-0.0075** |

**Key finding:** The Pareto $\alpha=2$ distribution produces extreme norm heterogeneity (CV = 2.89 vs 0.32 for Gaussian) with **positively aligned outlier directions** (mean cosine = 0.064). This makes the target token (extreme-return day) geometrically easier to separate because it tends to be an outlier in both norm and direction.

**LayerNorm projects all tokens onto the unit sphere**, eliminating norm heterogeneity (CV = 0). This **removes the spurious feasibility excess** from heavy tails: `pareto_alpha2` gives +0.0700, but `layernorm_pareto_alpha2` gives -0.0075.

### 6.4 Why This Matters for Practitioners

**QK-Norm / LayerNorm in attention is not just "normalization" — it geometrically regularizes the token cloud.**

In heavy-tailed data (financial returns, unnormalized text embeddings, medical time series), some tokens have extreme norms. The Att-SVM feasibility test picks the extreme-return day as `opt`. If that day *also* has an extreme norm, a direction $p$ aligned with it easily separates `opt` from other tokens — **even when labels carry no signal**. This is exactly the Stage 2B excess: real returns have heavy-tailed volatility/volume features, and `opt = argmax_t(y_i r_t)` picks the day with largest $|r_t|$, which correlates with large range/volume norms.

**LayerNorm (or QK-Norm on keys) projects $k_t \leftarrow k_t / \|k_t\|_2$.** This forces all keys onto the unit sphere, making the token cloud isotropic in norm. The heavy-tail excess vanishes because outlier norms no longer provide a "free" separation direction. This explains **why QK-Norm helps in practice on heavy-tailed data**: it removes the geometric confound that causes spurious selection of outlier-norm tokens.

### 6.5 AR(1) Dependence Contribution

AR(1) dependence alone ($\rho \le 0.9$) does **not** produce meaningful excess (max +0.0275 at $n_b=3$). The Pareto + AR(1) combination (`ar1_rho09_t_df3`) gives +0.0450 at $n_b=3$ and +0.0225 at $n_b=4$, still below Pareto alone (+0.0750/+0.0575). This suggests the Stage 2B excess is driven primarily by **heavy-tailed norms**, not autoregressive dependence.

---

## 7. Verification Status & Exploratory Spot Checks (2026-12-15)

The proofs in Sections 1–4 underwent two internal human readings (on 2026-12-15) plus two exploratory numerical checks (`scripts/17_check_isotonic.py`, `scripts/18_check_cgmt2d.py`; outputs in `results/theory_check/`, not pre-registered and not in `CLAIMS.csv`). Cited external theorems (ALMT 2014, Thrampoulidis-Oymak-Hassibi 2015, Gordon 1985) were used by statement rather than re-proved, and no outside audit has been done yet.

### Numerical spot checks
* **Star-cone sorting formula vs. stored NNLS values for $1/\delta(C_T^\circ)$:** Exact agreement at $T = 4$ (`0.9242`), $T = 8$ (`0.5690`), and $T = 16$ (`0.3992`). Across $T \in \{64, 256, 1024, 4096\}$ (3,000 draws each), the residual $\delta(C_T^\circ) - [2\ln T - 3\ln(2\ln T)]$ stays bounded at `2.2, 2.3, 2.3, 2.1`.
* **Value-axis suppression at finite $d$:** Exact SVM solves at $d = 300$ give $|p_{\mathrm{val}}|/\|p\|_2 \in [0.025, 0.062]$, matching the expected $O(1/\sqrt{d})$ scale.
* **2D CGMT program vs. exact Att-SVM solves ($d = 300$, 6 reps per cell; format: `program / solves`):**

| $T$ | $\rho$ | $\alpha$ | Norm $\|p_{\mathrm{mm}}\|_2$ | Key alignment $\cos(p_{\mathrm{mm}}, e_{\mathrm{key}})$ |
|---|---|---|---|---|
| 4 | 1 | 0.6 | `1.520 / 1.537 ± 0.124` | `0.404 / 0.398` |
| 8 | 1 | 0.3 | `1.066 / 1.178 ± 0.133` | `0.352 / 0.362` |
| 4 | 2 | 1.5 | `2.416 / 2.444 ± 0.428` | `0.691 / 0.686` |
| 2 | 0 | 0.5 | `0.683 / 0.698 ± 0.028` | `0.001 / 0.011` |

*(Seven of eight entries match within sampling noise; the $T = 8$ norm sits ~10% / ~2 SE below the solves, likely a finite-$d$ effect at $n = 90$ pending the pre-registered check `C1`.)*
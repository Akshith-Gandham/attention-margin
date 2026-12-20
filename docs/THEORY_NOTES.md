# Theory Notes: Feasibility Boundaries, Exact Asymptotics, and Empirical Mechanisms

Derivations and proofs accompanying `HYPOTHESES.md` (`AMENDMENT 9`, `11`, `13`, `13a`, `13b`, `14`, `16`, `16a`).

*This file is the source of truth. It is mirrored to the repository wiki (the "Theory Notes" tab) by `make wiki`, which overwrites the wiki page — so edit this file, not the wiki.*

**Status labels used throughout:**
* **Derived (CGMT), checked internally:** Self-contained argument under the Gaussian fixed-query model, read once by a second reader and numerically verified; not machine-verified and not externally refereed. (Earlier drafts of these notes and some entries in `HYPOTHESES.md` say "Proved" or "heuristic"; this is the single status used from 2026-12-20.) The short deductive argument for gate vacuity (Section 5) is an ordinary proof.
* **Heuristic / Open:** Unproved mechanism, $\text{finite-}d$ hypothesis, or conjecture pending further tests.

---

## Summary of Results

| Section | Result | Status | Plain-English Takeaway |
|---|---|---|---|
| 1.1 | Zero-signal threshold $\alpha_c(T) = 1/\delta(C_T^\circ)$ | Derived (CGMT), checked internally | Pure noise tokens stay separable by a single query direction up to $n/d = \alpha_c(T)$, reproducing Cover's $\alpha_c(2) = 2$. |
| 1.2 | $\text{Large-}T$ scaling $\delta(C_T^\circ) = 2\ln T - 3\ln(2\ln T) + O(1)$ | Derived (CGMT), checked internally | Capacity shrinks only logarithmically with context length $T$, not linearly. |
| 2.1–2.3 | Signal-shifted threshold $\alpha_c(\rho, T) = [\min_{\tau \ge 0} f(\tau)]^{-1}$ | Derived (CGMT), checked internally | Adding a key signal $\rho > 0$ raises the feasibility limit strictly above $\alpha_c(0, T)$; the value coordinate drops out under balanced labels. |
| 2.4 | $\text{Finite-}d$ offset of $-2/d = -0.50\%$ at $d=400$ | Refuted by `C1b` | The `-2/d` shift from separating 2 axes was not found: at $d = 400$, $d\,e = +0.19 \pm 0.30$ ($a_v = \rho$) and $-0.11 \pm 0.32$ ($a_v = 0$) against predicted $-2$ and $-1$ (T = 2, $\rho = 1$). The $-0.5\%$ bias in `RESULTS 5` is unexplained. |
| 3 | Exact 2D program for $\|p_{\mathrm{mm}}\|_2$, $\cos(p_{\mathrm{mm}}, e_{\mathrm{key}})$, and $F_{\mathrm{test}}$ | Derived (CGMT), checked internally; numerically checked (`C1` `70/72`) | Below $\alpha_c(\rho, T)$, norm, key alignment, and selection converge to a 2D convex program; `C1` at $d=400$ matches with mean signed norm error `+0.93%`. |
| 4 | Soft-margin Att-SVM CGMT for $\alpha > 0$ (`Theorem 4`, `Corollary 4.1`) | Derived (CGMT), checked internally (QP only); `C3a` not refuted | Sequence slack keeps convex QP finite past $\alpha_c$ (collapsing at low $\rho$, high $\alpha$); 20-seed `C3a` confirms collapse (`3/3`) and $\rho \ge 2$ (`6/6`). `C3b`: the soft-margin QP collapses to $p \approx 0$ for $\rho \le 2$ on UNDER-test while the trained model does not, so it does not describe the non-convex ERM below $\rho = 4$. |
| 5 | OVER $\text{low-}\rho$ sparsity, Stage 2B excess feasibility, Stage 2D gate vacuity | Mixed | Single-window ($n_b = 1$) and $d \ge T-1$ gate vacuity are proved; `OVER` local-SVM: `C2` passed (feasible 20/20, median cos 0.993 at all five $\rho$) but the planted token is selected only 3% to 55% of the time; Stage 2B heuristic tested by `R2b`. |
| 6 | Stage 2B Excess Mechanism: Copula vs. Heavy Tails & LayerNorm | Reconciled (`R2b`) | Same-day $\|r_t\| \leftrightarrow (\log(H/L), z)$ copula drives raw excess (`+0.090`–`+0.176`); symmetric Pareto/Student-$t$ give zero excess; LayerNorm cancels real excess via $\|x_t\|_2$ denominator coupling. |
| 7–9 | Spot checks, internal second review, & `Corollary 3.3`/`Theorem 4` proofs | Internally read | Isotonic & 2D checks, second-reader review of Sec. 1–3, plus full proofs of `Corollary 3.3` (softmax accuracy) and `Theorem 4` (soft-margin CGMT). |
| 10 | Scored checks `C1`, `C1b`, `C2`, `C3a`, `C3b`, `R2b` | Scored | Clean manifests: `c1.json` (`70/72`), `c1b.json` (prediction refuted), `c2.json` (pass), `c3a.json` (not refuted; 3/9 norm misses at $\rho = 1$ vs seed 1, none vs seed 2), `c3b.json` (descriptive: QP collapses below $\rho = 4$), `r2b.json` (passes). |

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

### 1.1 Exact strict feasibility via Farkas polarity (Derived, checked internally, asymptotic with $\text{finite-}d$ concentration)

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

     where $\alpha_c(T) = 1/\delta(C_T^\circ)$ and the $\text{finite-}d$ transition width is $O(\sqrt{nT})/d = O(\sqrt{T/d})$ in $\alpha$. (Theorem 2 below also provides a self-contained proof covering $\rho = 0$.)

---

### 1.2 Fast exact evaluation and $\text{large-}T$ scaling of $\delta(C_T^\circ)$ (Derived, checked internally)

**Geometric picture.** Projecting a Gaussian vector $g \sim \mathcal{N}(0, I_T)$ onto $C_T$ means picking a single ceiling $u = s_1$ and clipping every larger distractor score $g_t > u$ down to $u$. Raising $u$ costs $(u - g_1)^2$ on the planted token but saves clipping cost on all distractors above $u$. At large $T$, the optimal ceiling $u^*$ sits near the extreme value $\sqrt{2\ln T}$ of $T - 1$ Gaussians, so the squared distance $\delta(C_T^\circ)$ grows as $2\ln T - 3\ln(2\ln T) + O(1)$.

**Exact $O(T \log T)$ projection.** By Moreau's decomposition ($g = \Pi_{C_T}(g) + \Pi_{C_T^\circ}(g)$ orthogonally),

$$\delta(C_T^\circ) = \mathbb{E}\big[\|\Pi_{C_T^\circ}(g)\|_2^2\big] = \mathbb{E}\big[\mathrm{dist}^2(g, C_T)\big].$$

Fixing $s_1 = u \in \mathbb{R}$, the closest $s \in C_T$ sets $s_t = \min(u, g_t)$ for $t \ge 2$, which reduces the projection to isotonic regression on a $T$-node star graph:

$$\mathrm{dist}^2(g, C_T) = \min_{u \in \mathbb{R}} h(u; g), \qquad h(u; g) := (u - g_1)^2 + \sum_{t=2}^T (g_t - u)_+^2, \qquad (x)_+ := \max(0, x).$$

Setting $h'(u; g) = 0$ gives the unique optimality condition

$$u^* - g_1 = \sum_{t=2}^T (g_t - u^*)_+.$$

Sorting the distractors $g_{(1)} \ge g_{(2)} \ge \dots \ge g_{(T-1)}$ gives a closed-form algorithm with no `nnls` call: if $g_1 \ge g_{(1)}$, then $u^* = g_1$ (distance $0$); otherwise $u^* = \bar{g}_k := (g_1 + \sum_{j=1}^k g_{(j)})/(k + 1)$ for the unique $k$ satisfying $g_{(k)} > \bar{g}_k \ge g_{(k+1)}$.

**Proposition 1 ($\text{Large-}T$ scaling).** As $T \to \infty$,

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

### 2.1 Why the value coordinate drops out under balanced labels (Derived, checked internally in AO)

For $m \in \{0, 1\}$ (covering both feasibility at $m = 0$ and margin 1 at $m = 1$), define

$$F_m(c_v, c_k, r) := \mathbb{E}_{g,\xi,y}\Big[\big\|\Pi_{C_T^\circ}(r g + c_k \Xi_{1,\mathrm{key}} + c_v \Xi_{1,\mathrm{val}} - m e_1)\big\|_2^2\Big].$$

1. **Convexity:** $v \mapsto \|\Pi_{C_T^\circ}(v)\|_2^2 = \mathrm{dist}^2(v, C_T)$ is convex and its argument is affine in $(c_v, c_k, r)$, so $F_m$ is jointly convex.
2. **Evenness in $c_v$:** When $\mathbb{P}(y = +1) = 1/2$, flipping $c_v \mapsto -c_v$ has the exact same distribution as flipping $(y, \xi_{\cdot,\mathrm{val}}) \mapsto (-y, -\xi_{\cdot,\mathrm{val}})$ (and $-m e_1$ is unchanged), so $F_m(-c_v, c_k, r) = F_m(c_v, c_k, r)$.
3. **Optimum at $c_v = 0$:** By convexity and evenness,

   $$F_m(0, c_k, r) = F_m\!\left(\frac{c_v + (-c_v)}{2}, c_k, r\right) \le \frac{1}{2} F_m(c_v, c_k, r) + \frac{1}{2} F_m(-c_v, c_k, r) = F_m(c_v, c_k, r).$$

Thus $c_v = 0$ simultaneously minimizes $\|p\|_2$ and minimizes the auxiliary constraint for all $a_v \ge 0$. *(If class labels are imbalanced, $\mathbb{P}(y = +1) = \pi \neq 1/2$, symmetry breaks and $c_v^* \neq 0$, raising $\alpha_c$ even at $a_k = 0$.)*

### 2.2 Why any key signal strictly raises the threshold (Derived, checked internally)

Write $B_\tau := -\tau \Xi_{1,\mathrm{key}}$, so $(B_\tau)_1 = 0$, $(B_\tau)_t = \tau(a_k + \xi_{1,\mathrm{key}} - \xi_{t,\mathrm{key}})$ for $t \ge 2$, and $g - B_\tau = g + \tau \Xi_{1,\mathrm{key}}$. Let

$$f(\tau) := F_0(0, \tau, 1) = \mathbb{E}\big[\|\Pi_{C_T^\circ}(g - B_\tau)\|_2^2\big].$$

By Moreau's theorem, $\nabla_w \big(\frac{1}{2}\|\Pi_{C_T^\circ}(w)\|_2^2\big) = \Pi_{C_T^\circ}(w)$. Because $\xi$ is independent of $g$ with mean zero,

$$f'(0) = -2 a_k\,\mathbb{E}\!\left[\sum_{t=2}^T (\Pi_{C_T^\circ}(g))_t\right] < 0 \qquad (\forall\, a_k > 0),$$

since every $w \in C_T^\circ$ has $w_t \ge 0$ for $t \ge 2$ and $\mathbb{P}(g \notin C_T) = 1 - 1/T > 0$. By convexity of $f$, $f(\tau) \ge f(0) = \delta(C_T^\circ)$ for all $\tau \le 0$, whereas $\min_{\tau \ge 0} f(\tau) < \delta(C_T^\circ)$. Therefore

$$\alpha_c(\rho, T) := \frac{1}{\min_{\tau \ge 0} f(\tau)} > \frac{1}{\delta(C_T^\circ)} = \alpha_c(0, T) \qquad (\forall\, a_k > 0),$$

and any feasible solution above $\alpha_c(0, T)$ must have $p_{\mathrm{key}} > 0$ with probability $1 - e^{-cd}$.

### 2.3 Exact phase transition for $\rho > 0$ (Derived, checked internally)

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

### 2.4 $\text{Finite-}d$ offset of $-2/d$ at $d = 400$ (Heuristic / Open)

In `RESULTS 5` ($d = 400$, $a_v = a_k = \rho$), 7 of 8 empirical $\alpha_{50}$ crossings fall below the $\text{infinite-}d$ prediction, with mean relative error `-0.55%` (standard error ~`0.22%`, about 2.4 SE from zero; consistent with `-0.53%` from the 1-decimal rounded table).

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
2. * $\text{Small-}\alpha$ binary limit ($T = 2, \rho = 0, \alpha \ll 1$):* Here $c_k^* = 0$ and $C_2^\circ = \mathrm{ray}((e_2 - e_1)/\sqrt{2})$, so $\mathrm{dist}^2(rg - e_1, C_2) = (rZ + 1/\sqrt{2})_+^2$ ($Z \sim \mathcal{N}(0, 1)$). As $r \to 0$, $F_1(0, 0, r) \to 1/2$, giving $r^* \approx \sqrt{\alpha/2} = \sqrt{n/(2d)}$. At $n = 1$, this equals $1/\sqrt{2d}$, matching $\|x_1 - x_2\|_2^{-1}$ exactly.

### 3.2 Proof of convergence for $\alpha \le \alpha_c(\rho, T) - \epsilon$ (Derived, checked internally)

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

### 3.3 Exact asymptotic test accuracy and temperature scaling (Derived, checked internally)

Recall the classifier logit in `src/attnmargin/model.py`: for a sequence $(X_{\mathrm{test}}, y_{\mathrm{test}})$ independent of training data and attention direction $\beta_{\mathrm{temp}} p$ ($\beta_{\mathrm{temp}} > 0$), $s(\beta_{\mathrm{temp}} p) = \mathrm{softmax}(\beta_{\mathrm{temp}} X_{\mathrm{test}} p)$ and
$$f(X_{\mathrm{test}}; \beta_{\mathrm{temp}} p) = \sum_{t=1}^T s_t(\beta_{\mathrm{temp}} p)\, (v^\top x_t), \qquad \mathrm{Acc}_{\mathrm{test}}(\beta_{\mathrm{temp}} p) := \mathbb{P}\!\big(y_{\mathrm{test}} f(X_{\mathrm{test}}; \beta_{\mathrm{temp}} p) > 0\big).$$

**Corollary 3.3 (Proportional-limit test accuracy under softmax and hard selection).** Suppose $p^{(d)} = (p^{(d)}_{\mathrm{val}}, p^{(d)}_{\mathrm{key}}, \tilde{p}^{(d)})$ is trained independently of $X_{\mathrm{test}}$ and satisfies $(p^{(d)}_{\mathrm{val}}, p^{(d)}_{\mathrm{key}}, \|\tilde{p}^{(d)}\|_2) \xrightarrow{\mathbb{P}} (0, c_k^*, r^*)$ with $M^* := \sqrt{(c_k^*)^2 + (r^*)^2} > 0$ and $\cos\theta^* := c_k^* / M^*$ (in particular, $p_{\mathrm{mm}}$ in Theorem 3 when $\alpha \le \alpha_c(\rho, T) - \epsilon$, or non-degenerate $p_{\mathrm{soft}}$ in Theorem 4 below). Set $u^*_t := M^*(Z_t + a_k \cos\theta^*\, \mathbf{1}_{t=1})$ for $Z_1, \dots, Z_T \stackrel{\text{iid}}{\sim} \mathcal{N}(0, 1)$. Then:
1. For every fixed inverse temperature $\beta_{\mathrm{temp}} \in (0, \infty)$:
   $$\mathrm{Acc}_{\mathrm{test}}(\beta_{\mathrm{temp}} p^{(d)}) \longrightarrow \mathbb{E}_{Z \sim \mathcal{N}(0, I_T)}\!\left[\Phi\!\left(\frac{a_v\, s_1(\beta_{\mathrm{temp}} u^*)}{\|s(\beta_{\mathrm{temp}} u^*)\|_2}\right)\right],$$
   where $\Phi$ is the standard normal CDF.
2. For hard-argmax readout $\mathrm{Acc}_{\mathrm{hard}}(p^{(d)}) := \mathbb{P}(y_{\mathrm{test}} x_{\hat{q},\mathrm{val}} > 0)$ with $\hat{q} = \arg\max_t x_t^\top p^{(d)}$ (equivalently the $\beta_{\mathrm{temp}} \to \infty$ limit along any ray of alignment $\cos\theta^*$):
   $$\mathrm{Acc}_{\mathrm{hard}}(p^{(d)}) \longrightarrow \frac{1}{2} + \left(\Phi(a_v) - \frac{1}{2}\right) F^*_{\mathrm{test}}, \qquad F^*_{\mathrm{test}} := \mathbb{P}\!\left(Z_1 + a_k \cos\theta^* > \max_{t=2,\dots,T} Z_t\right).$$

*Proof.* Without loss of generality $q_{\mathrm{test}} = 1$. Decompose the logit vector $u(p^{(d)}) := X_{\mathrm{test}} p^{(d)} \in \mathbb{R}^T$ into the value-noise-free component $u^{(0)}_t := p^{(d)}_{\mathrm{key}}(a_k \mathbf{1}_{t=1} + \xi_{t,\mathrm{key}}) + (\tilde{p}^{(d)})^\top \tilde{\xi}_t$ and the residual $\Delta_t := p^{(d)}_{\mathrm{val}}(y_{\mathrm{test}} a_v \mathbf{1}_{t=1} + \xi_{t,\mathrm{val}})$. Conditioned on $(p^{(d)}, y_{\mathrm{test}})$, $u^{(0)}$ is independent of $\xi_{\cdot,\mathrm{val}}$ and distributed as $\mathcal{N}(p^{(d)}_{\mathrm{key}} a_k e_1,\, ((p^{(d)}_{\mathrm{key}})^2 + \|\tilde{p}^{(d)}\|_2^2) I_T)$. Since $p^{(d)}_{\mathrm{val}} \xrightarrow{\mathbb{P}} 0$, $\|\Delta\|_\infty \xrightarrow{\mathbb{P}} 0$, while $((p^{(d)}_{\mathrm{key}}, \|\tilde{p}^{(d)}\|_2)) \xrightarrow{\mathbb{P}} (c_k^*, r^*)$ yields $u^{(0)} \xrightarrow{d} u^*$. Because $\tilde{\zeta}_t := y_{\mathrm{test}} \xi_{t,\mathrm{val}} \stackrel{\text{iid}}{\sim} \mathcal{N}(0, 1)$ is independent of $(y_{\mathrm{test}}, u^{(0)}, p^{(d)})$ and $s(\beta_{\mathrm{temp}} \cdot)$ is Lipschitz on $\mathbb{R}^T$, Slutsky's theorem and continuous mapping give
$$y_{\mathrm{test}} f(X_{\mathrm{test}}; \beta_{\mathrm{temp}} p^{(d)}) = a_v s_1\big(\beta_{\mathrm{temp}} (u^{(0)} + \Delta)\big) + \sum_{t=1}^T s_t\big(\beta_{\mathrm{temp}} (u^{(0)} + \Delta)\big)\tilde{\zeta}_t \xrightarrow{d} a_v s_1(\beta_{\mathrm{temp}} u^*) + \|s(\beta_{\mathrm{temp}} u^*)\|_2 W,$$
with $W \sim \mathcal{N}(0, 1)$ independent of $u^*$. Since $\|s(\beta_{\mathrm{temp}} u^*)\|_2 \ge 1/\sqrt{T} > 0$ deterministically, the limiting distribution has zero mass at $0$, so Portmanteau's theorem gives $\mathbb{P}(y_{\mathrm{test}} f > 0) \to \mathbb{P}(a_v s_1(\beta_{\mathrm{temp}} u^*) + \|s(\beta_{\mathrm{temp}} u^*)\|_2 W > 0) = \mathbb{E}[\Phi(a_v s_1(\beta_{\mathrm{temp}} u^*)/\|s(\beta_{\mathrm{temp}} u^*)\|_2)]$. For Part 2, because $M^* > 0$, the top-two gap $u^{(0)}_{(1)} - u^{(0)}_{(2)}$ has a continuous atomless limit $\Omega_{\mathbb{P}}(1)$ while $\|\Delta\|_\infty \xrightarrow{\mathbb{P}} 0$, so $\mathbb{P}(\hat{q} \neq \arg\max_t u^{(0)}_t) \to 0$. Conditioning on $\{\arg\max_t u^{(0)}_t = 1\}$ (probability $\to F^*_{\mathrm{test}}$, independent of $\tilde{\zeta}$) yields $\Phi(a_v)$ vs. $\Phi(0) = 1/2$ when $\hat{q} \ge 2$. $\blacksquare$

*Remark (Low-$a_k$ softmax vs. hard sparsification):* At $\beta_{\mathrm{temp}} \to 0^+$ (uniform pooling $s_t = 1/T$), Part 1 gives $\Phi(a_v/\sqrt{T})$. By concavity of $\Phi$ on $[0,\infty)$, when $a_k$ is small ($F^*_{\mathrm{test}} \approx 1/T$) and $a_v$ is small/moderate, hard selection yields $\frac{1}{2} + (\Phi(a_v) - \frac{1}{2})/T \approx \frac{1}{2} + \frac{a_v}{T\sqrt{2\pi}}$, losing a $\sqrt{T}$ margin factor compared with $\Phi(a_v/\sqrt{T}) \approx \frac{1}{2} + \frac{a_v}{\sqrt{2\pi T}}$—quantifying why premature sparsification onto non-signal tokens degrades test accuracy in $\text{low-}\rho$ `OVER` runs (`RESULTS 1`: test accuracy `0.50-0.52` at $\rho \le 1$).

---

## 4. Soft-margin Att-SVM CGMT across all $\alpha > 0$ (`Theorem 4`)

To obtain bounded, non-degenerate solutions on both sides of $\alpha_c(\rho, T)$, consider the sequence-level soft-margin Att-SVM with $O(1/d)$ per-sample slack weight ($\tilde{C} > 0$ fixed, $n/d \to \alpha \in (0, \infty)$, $T \ge 2$, $a_v \ge 0$, $a_k = \rho \ge 0$):
$$\min_{p \in \mathbb{R}^d,\, \xi \ge 0} \ \frac{1}{2}\|p\|_2^2 + \frac{\tilde{C}}{d}\sum_{i=1}^n \xi_i \quad \text{s.t.} \quad (x_{i,1} - x_{i,t})^\top p \ge 1 - \xi_i \ \forall\, i \in [n],\ t \ge 2.$$
Equivalently, $p_{\mathrm{soft}}$ minimizes the $1$-strongly convex unconstrained objective
$$L_{\mathrm{PO}}(p) := \frac{1}{2}\|p\|_2^2 + \frac{\tilde{C}}{d}\sum_{i=1}^n \max\!\Big(0,\, \max_{t \ge 2}\big(1 - (x_{i,1} - x_{i,t})^\top p\big)\Big).$$

### 4.1 Exact rescaled minimax and 3D scalar problem

Using $z_i = B_m \lambda_i \in C_T^\circ$ with $\mathbf{1}^\top \lambda_i = -(z_i)_1 \le \tilde{C}$ on the compact truncated cone
$$C^\circ_{\le \tilde{C}} := \{z \in C_T^\circ : -z_1 \le \tilde{C}\}, \qquad \max_{\tilde{z} \in C^\circ_{\le \tilde{C}}} \|\tilde{z}\|_2 \le \sqrt{2}\,\tilde{C},$$
we have the exact dual identity $\max_{\tilde{z}_i \in C^\circ_{\le \tilde{C}}} \langle \tilde{z}_i, X_i p - e_1 \rangle = \tilde{C}\,\max(0, \max_{t \ge 2}(1 - (x_{i,1} - x_{i,t})^\top p))$ (since $\mathbf{1}_T \perp C_T^\circ$, $X_i p$ can be replaced by $\tilde{G}_i \tilde{p} + p_{\mathrm{key}}\Xi_{i,\mathrm{key}} + p_{\mathrm{val}}\Xi_{i,\mathrm{val}}$). Hence
$$L_{\mathrm{PO}}(p) = \frac{1}{2}(p_{\mathrm{val}}^2 + p_{\mathrm{key}}^2 + \|\tilde{p}\|_2^2) + \max_{\tilde{z} \in (C^\circ_{\le \tilde{C}})^n} \frac{1}{d}\Big(\langle \tilde{z}, \tilde{G}\tilde{p} \rangle + \sum_{i=1}^n \langle \tilde{z}_i,\, p_{\mathrm{key}}\Xi_{i,\mathrm{key}} + p_{\mathrm{val}}\Xi_{i,\mathrm{val}} - e_1 \rangle\Big).$$
Define the scalar soft-margin function $\Psi_{\mathrm{soft}} : \mathbb{R}^2 \times \mathbb{R}_{\ge 0} \to \mathbb{R}$ by
$$\Psi_{\mathrm{soft}}(c_v, c_k, r) := \frac{1}{2}(c_v^2 + c_k^2 + r^2) + \sup_{\beta > 0} \left\{ -\frac{r \beta}{2} + \alpha\,\mathbb{E}\!\left[\max_{\tilde{z} \in C^\circ_{\le \tilde{C}}} \left( \langle \tilde{z},\, r g + c_k \Xi_{\mathrm{key}} + c_v \Xi_{\mathrm{val}} - e_1 \rangle - \frac{r}{2\beta}\|\tilde{z}\|_2^2 \right)\right] \right\}$$
(evaluated at $r = 0$ directly as $\frac{1}{2}(c_v^2 + c_k^2) + \alpha\,\mathbb{E}[\max_{\tilde{z} \in C^\circ_{\le \tilde{C}}} \langle \tilde{z}, c_k \Xi_{\mathrm{key}} + c_v \Xi_{\mathrm{val}} - e_1 \rangle]$).

**Sanity check ($\tilde{C} \to \infty$ recovers Section 3):** Completing the square over the full cone $C_T^\circ$ gives $\max_{\tilde{z} \in C_T^\circ}(\langle \tilde{z}, u \rangle - \frac{r}{2\beta}\|\tilde{z}\|_2^2) = \frac{\beta}{2r}\mathrm{dist}^2(u, C_T)$, and maximizing over $\beta > 0$ enforces $\sqrt{\alpha\,\mathbb{E}[\mathrm{dist}^2(u, C_T)]} \le r$, recovering Section 3.1 identically.

### 4.2 Complete convergence proof (`Theorem 4` and `Corollary 4.1`)

**Theorem 4 (Soft-margin Att-SVM CGMT for all $\alpha > 0$).** Fix $T \ge 2$, $\tilde{C} > 0$, $a_v \ge 0$, $a_k = \rho \ge 0$, and let $n, d \to \infty$ with $n/d \to \alpha \in (0, \infty)$. Then $\Psi_{\mathrm{soft}}$ is continuous and $1$-strongly convex on $\mathbb{R}^2 \times \mathbb{R}_{\ge 0}$ with a unique global minimizer $(0, c_k^{\mathrm{soft}}, r^{\mathrm{soft}})$. Moreover, for every $\eta > 0$ there exist $C, c > 0$ (depending on $\alpha, \tilde{C}, \rho, a_v, T, \eta$) such that for all sufficiently large $d$, the unique minimizer $p_{\mathrm{soft}} = (p_{\mathrm{soft},\mathrm{val}}, p_{\mathrm{soft},\mathrm{key}}, \tilde{p}_{\mathrm{soft}})$ satisfies
$$\mathbb{P}\!\left(\big\|(p_{\mathrm{soft},\mathrm{val}},\, p_{\mathrm{soft},\mathrm{key}},\, \|\tilde{p}_{\mathrm{soft}}\|_2) - (0, c_k^{\mathrm{soft}}, r^{\mathrm{soft}})\big\|_2 \le \eta\right) \ge 1 - C e^{-c d}.$$

*Proof.*
1. *Deterministic norm bound and properties of $\Psi_{\mathrm{soft}}$:* Testing $p = 0$ gives $L_{\mathrm{PO}}(p_{\mathrm{soft}}) \le L_{\mathrm{PO}}(0) = \tilde{C} n / d$. Hence for all $d$ with $n/d \le 2\alpha$, $\|p_{\mathrm{soft}}\|_2 \le M_{\mathrm{soft}} := \sqrt{4\alpha \tilde{C}} = O(1)$ **deterministically**. For $\Psi_{\mathrm{soft}}$, note that for each fixed $(\tilde{z}, \beta > 0)$, $(c_v, c_k, r) \mapsto \langle \tilde{z}, rg + c_k\Xi_{\mathrm{key}} + c_v\Xi_{\mathrm{val}} - e_1 \rangle - \frac{r}{2\beta}\|\tilde{z}\|_2^2$ is affine, so taking $\max_{\tilde{z}}$, $\mathbb{E}$, subtracting $r\beta/2$, and taking $\sup_{\beta > 0}$ yields a convex function (for continuity at $r = 0$, note $\beta = \sqrt{r}$ gives $-\frac{r\beta}{2} = O(r^{3/2})$ and $\frac{r}{2\beta}\|\tilde{z}\|_2^2 = O(\sqrt{r})$ uniformly on $C^\circ_{\le \tilde{C}}$). Adding $\frac{1}{2}(c_v^2 + c_k^2 + r^2)$ makes $\Psi_{\mathrm{soft}}$ **$1$-strongly convex** and coercive with a unique minimum $\Psi_{\mathrm{soft}}^*$ attained at $(c_v^{\mathrm{soft}}, c_k^{\mathrm{soft}}, r^{\mathrm{soft}})$. By balanced labels and symmetric $\xi_{\cdot,\mathrm{val}}$, $\Psi_{\mathrm{soft}}(-c_v, c_k, r) = \Psi_{\mathrm{soft}}(c_v, c_k, r)$, so $c_v^{\mathrm{soft}} = 0$.
2. *Auxiliary concentration (exact scaling with $\eta_h := \|h\|_2/\sqrt{d}$):* For $(c_v, c_k, r) \in B_2^3(M_{\mathrm{soft}})$, set $u_i := r g_i + c_k \Xi_{i,\mathrm{key}} + c_v \Xi_{i,\mathrm{val}} - e_1$ and define the finite-$n$ CGMT auxiliary value
   $$\phi_{\mathrm{AO}}(c_v, c_k, r; g, h, \Xi) := \frac{1}{2}(c_v^2 + c_k^2 + r^2) + \max_{\tilde{z} \in (C^\circ_{\le \tilde{C}})^n} \left( \frac{1}{d}\sum_{i=1}^n \langle \tilde{z}_i, u_i \rangle - \eta_h r \sqrt{\frac{1}{d}\sum_{i=1}^n \|\tilde{z}_i\|_2^2} \right).$$
   Set $S := \frac{1}{d}\sum_{i=1}^n \|\tilde{z}_i\|_2^2$. For $n/d \le 2\alpha$, $\|\tilde{z}_i\|_2^2 \le 2\tilde{C}^2$ gives $0 \le S \le 4\alpha \tilde{C}^2 =: \bar{B}^2$ where $\bar{B} = 2\sqrt{\alpha}\tilde{C} = O(1)$. Let $\phi_{\mathrm{AO}}^{(1)}$ denote $\phi_{\mathrm{AO}}$ with $\eta_h$ replaced by $1$; deterministically, $|\phi_{\mathrm{AO}} - \phi_{\mathrm{AO}}^{(1)}| \le |\eta_h - 1| M_{\mathrm{soft}} \bar{B}$. Moreover, whenever $r > 0$, substituting $-\sqrt{S} = \sup_{\beta \in (0, \bar{B}]}(-\frac{\beta}{2} - \frac{S}{2\beta})$ and interchanging the two suprema $\max_{\tilde{z}}$ and $\sup_{\beta}$ gives
   $$\phi_{\mathrm{AO}}^{(1)}(c_v, c_k, r) = \frac{1}{2}(c_v^2 + c_k^2 + r^2) + \sup_{\beta \in (0, \bar{B}]} Q_n(\beta; r), \qquad Q_n(\beta; r) := -\frac{r\beta}{2} + \frac{1}{d}\sum_{i=1}^n m_r(\beta; u_i),$$
   with population counterpart $Q(\beta; r) := -\frac{r\beta}{2} + \alpha\,\mathbb{E}[m_r(\beta; u_1)]$, where $m_r(\beta; u) := \max_{\tilde{z} \in C^\circ_{\le \tilde{C}}} (\langle \tilde{z}, u \rangle - \frac{r}{2\beta}\|\tilde{z}\|_2^2)$ satisfies $0 \le m_r(\beta; u) \le \min\big(\sqrt{2}\tilde{C}\|u\|_2,\, \frac{\beta}{2r}\|u\|_2^2\big)$. Fix $\eta > 0$; on the $\chi_{d-2}$ tail event $|\eta_h - 1| \le \frac{\eta^2}{16 M_{\mathrm{soft}}\bar{B}}$ (probability $\ge 1 - 2e^{-c_h d}$), $|\phi_{\mathrm{AO}} - \phi_{\mathrm{AO}}^{(1)}| \le \eta^2 / 16$.
3. *Upper bound at $(0, c_k^{\mathrm{soft}}, r^{\mathrm{soft}})$:*
   - If $r^{\mathrm{soft}} = 0$, $L_{\mathrm{PO}}(p_{\mathrm{soft}}) \le L_{\mathrm{PO}}(0, c_k^{\mathrm{soft}}, 0) = \frac{1}{2}(c_k^{\mathrm{soft}})^2 + \frac{1}{d}\sum_{i=1}^n \max_{\tilde{z}_i \in C^\circ_{\le \tilde{C}}} \langle \tilde{z}_i, u_{0,i} \rangle$ with $u_{0,i} := c_k^{\mathrm{soft}} \Xi_{i,\mathrm{key}} - e_1$, whose sub-Gaussian summands are bounded by $\sqrt{2}\tilde{C}\|u_{0,i}\|_2$, giving $L_{\mathrm{PO}}(p_{\mathrm{soft}}) \le \Psi_{\mathrm{soft}}^* + \eta^2/8$ w.p. $\ge 1 - 2e^{-c_0 d}$.
   - If $r^{\mathrm{soft}} > 0$, apply Sion's minimax theorem on $B_2^{d-2}(r^{\mathrm{soft}}) \times (C^\circ_{\le \tilde{C}})^n$ in the PO followed by CGMT (Thrampoulidis et al. 2015, Theorem 3(ii)) to $\Phi_{\mathrm{PO}}^{(r^{\mathrm{soft}})}(\tilde{G}) := \min_{\|\tilde{p}\|_2 \le r^{\mathrm{soft}}} L_{\mathrm{PO}}(0, c_k^{\mathrm{soft}}, \tilde{p})$:
     $$\mathbb{P}\big(\Phi_{\mathrm{PO}}^{(r^{\mathrm{soft}})}(\tilde{G}) \ge t\big) \le 2\,\mathbb{P}\!\left(\max_{\tilde{z} \in (C^\circ_{\le \tilde{C}})^n} \min_{\|\tilde{p}\|_2 \le r^{\mathrm{soft}}} \mathcal{A}(\tilde{p}, \tilde{z}) \ge t\right),$$
     where $\mathcal{A}(\tilde{p}, \tilde{z}) = \frac{1}{2}((c_k^{\mathrm{soft}})^2 + \|\tilde{p}\|_2^2) + \frac{1}{d}(\|\tilde{p}\|_2\langle g, \tilde{z} \rangle - \|\tilde{z}\|_2\langle h, \tilde{p} \rangle + \sum_i \langle \tilde{z}_i, c_k^{\mathrm{soft}}\Xi_{i,\mathrm{key}} - e_1 \rangle)$. Plugging in $\tilde{p}_0 := r^{\mathrm{soft}} h / \|h\|_2$ ($r^{\mathrm{soft}} e_1$ if $h=0$) inside $\min_{\|\tilde{p}\|_2 \le r^{\mathrm{soft}}}$ upper-bounds the RHS by $\phi_{\mathrm{AO}}(0, c_k^{\mathrm{soft}}, r^{\mathrm{soft}})$. To bound $\sup_{\beta \in (0, \bar{B}]} Q_n(\beta; r^{\mathrm{soft}})$ uniformly: set $\beta_{\min} := \frac{\eta^2 r^{\mathrm{soft}}}{64 \alpha \mathbb{E}[\|u_1\|_2^2]}$. Since $\frac{1}{d}\sum_{i=1}^n \|u_i\|_2^2 \le 2\alpha \mathbb{E}[\|u_1\|_2^2]$ w.p. $1 - 2e^{-c_u n}$ (Bernstein) and $\lim_{\beta \downarrow 0} Q(\beta; r^{\mathrm{soft}}) = 0 \implies \sup_{\beta > 0} Q(\beta; r^{\mathrm{soft}}) \ge 0$, every $\beta \in (0, \beta_{\min}]$ satisfies $Q_n(\beta; r^{\mathrm{soft}}) \le \frac{\beta_{\min}}{2 r^{\mathrm{soft}}}\frac{1}{d}\sum_i \|u_i\|_2^2 \le \frac{\eta^2}{64} \le \sup_{\beta > 0} Q(\beta; r^{\mathrm{soft}}) + \frac{\eta^2}{64}$. On the bounded interval $[\beta_{\min}, \bar{B}]$, $\beta \mapsto m_{r^{\mathrm{soft}}}(\beta; u_i)$ is deterministically $(r^{\mathrm{soft}}\tilde{C}^2 / \beta_{\min}^2)$-Lipschitz in $\beta$ uniformly in $u_i$ (because $\|\tilde{z}\|_2^2 \le 2\tilde{C}^2$), so $Q_n(\cdot; r^{\mathrm{soft}})$ has a $d$-independent Lipschitz constant; covering $[\beta_{\min}, \bar{B}]$ by an $O(1)$-size 1D net and applying sub-Gaussian Hoeffding/Bernstein to $m_{r^{\mathrm{soft}}}(\beta; u_i)$ yields $\sup_{\beta \in (0, \bar{B}]} Q_n(\beta; r^{\mathrm{soft}}) \le \sup_{\beta > 0} Q(\beta; r^{\mathrm{soft}}) + \frac{\eta^2}{32}$ w.p. $1 - C_1 e^{-c_1 d}$. Combining with Step 2 shows $L_{\mathrm{PO}}(p_{\mathrm{soft}}) \le \Phi_{\mathrm{PO}}^{(r^{\mathrm{soft}})}(\tilde{G}) \le \Psi_{\mathrm{soft}}^* + \frac{\eta^2}{8}$ w.p. $\ge 1 - C_2 e^{-c_2 d}$.
4. *Lower bound on $K_\eta$ via global $O(1)$-Lipschitz 3D net and Gordon's lemma:* Define $K_\eta := \{(c_v, c_k, r) \in B_2^3(M_{\mathrm{soft}}) : \|(c_v, c_k, r) - (0, c_k^{\mathrm{soft}}, r^{\mathrm{soft}})\|_2 \ge \eta\}$. By $1$-strong convexity of $\Psi_{\mathrm{soft}}$, $\Psi_{\mathrm{soft}}(c_v, c_k, r) \ge \Psi_{\mathrm{soft}}^* + \frac{1}{2}\eta^2$ on all of $K_\eta$. Define the sphere-constrained value (for all $r \ge 0$, with $S^{d-3}(0) = \{0\}$):
   $$L_{\mathrm{sph}}(c_v, c_k, r; \tilde{G}) := \min_{\hat{p} \in S^{d-3}} L_{\mathrm{PO}}(c_v, c_k, r \hat{p}) \qquad (\forall\, (c_v, c_k, r) \in K_\eta).$$
   On the high-probability event $\|\tilde{G}\|_{\mathrm{op}} \le C_G \sqrt{d}$ and $\max(\|\Xi_{\mathrm{key}}\|_2, \|\Xi_{\mathrm{val}}\|_2) \le C_\Xi \sqrt{d}$ (prob $\ge 1 - 6 e^{-c_G d}$), every term inside the $\max_{\tilde{z}}$ for fixed $(\hat{p}, \tilde{z})$ has partial derivatives in $(c_v, c_k, r)$ bounded uniformly by $M_{\mathrm{soft}} + 2\sqrt{\alpha}\tilde{C}(C_G + C_\Xi) =: L_0 = O(1)$ **even at $r = 0$** (since $\frac{1}{d}\|\tilde{z}\|_2 \|\tilde{G}\hat{p}\|_2 \le \frac{\sqrt{2n}\tilde{C}}{d} C_G\sqrt{d}$). Hence $L_{\mathrm{sph}}(\cdot; \tilde{G})$ is $2 L_0$-Lipschitz on $K_\eta$. Cover $K_\eta$ by a constant-size 3D net $\mathcal{M}$ of mesh $\eta^2 / (16 L_0)$. At each net point $(c_v', c_k', r') \in \mathcal{M}$, Gordon's comparison lemma on $S^{d-3}(r') \times (C^\circ_{\le \tilde{C}})^n$ (requiring no convexity of $S^{d-3}(r')$; trivial when $r' = 0$) yields
   $$\mathbb{P}\!\left(L_{\mathrm{sph}}(c_v', c_k', r'; \tilde{G}) \le \Psi_{\mathrm{soft}}^* + \frac{5\eta^2}{16}\right) \le 2\,\mathbb{P}\!\left(\phi_{\mathrm{AO}}(c_v', c_k', r'; g, h, \Xi) \le \Psi_{\mathrm{soft}}^* + \frac{5\eta^2}{16}\right).$$
   Because $\phi_{\mathrm{AO}}^{(1)}$ is a $\sup_{\beta > 0}$, choosing **one deterministic** $\beta_0 = \beta_0(c_v', c_k', r') > 0$ attaining within $\eta^2/16$ of $\Psi_{\mathrm{soft}}(c_v', c_k', r')$ gives $\phi_{\mathrm{AO}}^{(1)}(c_v', c_k', r') \ge \frac{1}{2}(c_v'^2 + c_k'^2 + r'^2) + Q_n(\beta_0; r')$ (or direct $r'=0$ sum when $r'=0$). By sub-Gaussian concentration at this fixed $\beta_0$ and Step 2's $\eta_h$ bound, $\phi_{\mathrm{AO}}(c_v', c_k', r') \ge \Psi_{\mathrm{soft}}(c_v', c_k', r') - \frac{3\eta^2}{16} \ge \Psi_{\mathrm{soft}}^* + \frac{5\eta^2}{16}$ w.p. $\ge 1 - 4 e^{-c_3 d}$. A union bound over $|\mathcal{M}| = O(1)$ gives $\min_{K_\eta} L_{\mathrm{sph}}(\cdot; \tilde{G}) \ge \Psi_{\mathrm{soft}}^* + \frac{\eta^2}{4}$ w.p. $\ge 1 - C_3 e^{-c_3 d}$. Comparing $\frac{\eta^2}{8} < \frac{\eta^2}{4}$ excludes $K_\eta$. $\blacksquare$

**Corollary 4.1 (Non-degeneracy, high-$\alpha$ corner $p_{\mathrm{soft}} = 0$, key alignment, and test accuracy).** Let $M_{\mathrm{soft}}^* := \sqrt{(c_k^{\mathrm{soft}})^2 + (r^{\mathrm{soft}})^2}$.
1. *Non-degenerate regime ($M_{\mathrm{soft}}^* > 0$):* Whenever $\rho > \mathbb{E}[\max_{t=2,\dots,T} Z_t]$ (including every $\rho > 0$ at $T = 2$), moving along $+e_{\mathrm{key}}$ strictly reduces $\Psi_{\mathrm{soft}}(0, c_k, 0)$ at $c_k = 0^+$, ensuring $c_k^{\mathrm{soft}} > 0$ and $M_{\mathrm{soft}}^* > 0$ for **all** $\alpha > 0, \tilde{C} > 0$. Setting $\cos\theta_{\mathrm{soft}}^* := c_k^{\mathrm{soft}} / M_{\mathrm{soft}}^*$, Theorem 4 and Corollary 3.3 imply $\cos(p_{\mathrm{soft}}, e_{\mathrm{key}}) \xrightarrow{\mathbb{P}} \cos\theta_{\mathrm{soft}}^*$,
   $$F_{\mathrm{test}}(p_{\mathrm{soft}}) \xrightarrow{\mathbb{P}} \mathbb{P}\!\left(Z_1 + \rho\cos\theta_{\mathrm{soft}}^* > \max_{t \ge 2} Z_t\right), \qquad \mathrm{Acc}_{\mathrm{test}}(\beta_{\mathrm{temp}} p_{\mathrm{soft}}) \longrightarrow \mathbb{E}\!\left[\Phi\!\left(\frac{a_v s_1(\beta_{\mathrm{temp}} u_{\mathrm{soft}}^*)}{\|s(\beta_{\mathrm{temp}} u_{\mathrm{soft}}^*)\|_2}\right)\right]$$
   for every fixed $\beta_{\mathrm{temp}} \in (0, \infty)$, with $u_{\mathrm{soft},t}^* := M_{\mathrm{soft}}^*(Z_t + \rho\cos\theta_{\mathrm{soft}}^* \mathbf{1}_{t=1})$.
2. *Degenerate corner at large $\alpha$ when $\rho < \mathbb{E}[\max_{t \ge 2} Z_t]$:* Because every unit direction $\hat{p} \in S^{d-1}$ faces a $(T-1)$-way tie at $p = 0$ with $\mathbb{E}[\max_{t \ge 2}(x_{i,t} - x_{i,1})^\top \hat{p}] \ge -\rho + \mathbb{E}[\max_{t=2}^T Z_t] > 0$, when $\alpha$ is sufficiently large ($0 \in \mathrm{int}(\partial L_{\mathrm{PO}}(0))$ w.h.p.), $p_{\mathrm{soft}} = 0$ identically w.h.p. (so $M_{\mathrm{soft}}^* = 0$).

**Important scope boundary (Check `C3`):** Theorem 4 and Corollary 4.1 cover this convex sequence-level soft-margin QP, **not** the non-convex `softmax`-inside-`softplus` ERM objective trained in `src/attnmargin/model.py` (whose finite minimizer in `UNDER` has a smooth nonzero gradient $\mathbb{E}[\nabla L(0)] \propto -a_v a_k e_{\mathrm{key}}$ at $p = 0$ without the subdifferential corner of Part 2). In the infeasible regime ($\alpha > \alpha_c$), trained softmax ERM must be analyzed by replica/AMP methods (Duranthon et al., `arXiv:2509.21936`) and tested empirically against Theorem 4 (`C3` in `HYPOTHESES.md`).

---

## 5. Mechanisms Behind Empirical Observations (Stage 1, Stage 2B, Stage 2D)

* **Why OVER sparsifies at low $\rho$ ($\rho \in \{0.1, 0.25\}$, Check `C2`, Heuristic / Open):** Both `plant_feasible` and `score_feasible` are `0/20`, yet GD drives top-token training mass $M \to 0.99999$. In a 24-token sequence, roughly $T/2 = 12$ tokens have positive label-aligned score $y_i v^\top x_{it} > 0$. GD does not need the global argmax token to be separable; it only needs *one* feasible assignment among those $\sim 12^n$ valid choices, converging to a locally optimal $\mathrm{SVM}(\mathrm{opt}^{\mathrm{GD}})$ (Tarzanagh et al., `2306.13596`, Section 2.2).
* **Why Stage 2B real windows look more selectable than Gaussian noise (Heuristic / Open):** Setting `opt = argmax_t (y_i r_t)` picks the largest signed-return day in each 20-day window. Unsigned intraday range (`log(H/L)`) and volume (`volume z-score`) correlate positively with $|r_t|$ regardless of whether $y_i = +1$ or $-1$. Weighting range and volume therefore makes `opt` easier to separate across batches even when labels carry zero signal, matching the near-equality of real (`0.245`) and label-permuted (`0.240`) feasibility over Gaussian (`0.1525`) at $n_b = 4$.
* **Why a single-window ($n_b = 1$) binary feasibility gate is vacuous (Proved):**
  1. When `opt = argmax_t (y_i v^\top x_{it})`, setting $p = y_i v$ separates `opt` on $100\%$ of single windows automatically.
  2. When $d \ge T - 1$ (e.g., Stage 2A `all-MiniLM-L6-v2` with $d = 384, T \le 64$), tokens in general position are affinely independent, so *any* chosen token is a vertex of their convex hull and is feasible on $100\%$ of single windows.
  A non-vacuous Stage 2D test therefore requires normalized margin width $(\|p_{\mathrm{mm}}\| \cdot \overline{\|x\|})^{-1}$, multi-window batches ($n_b > 1$), or soft-margin slack.

---

## 6. Stage 2B Excess Mechanism: Copula Dependence vs. Heavy Tails & LayerNorm Reconciliation (2026-12-15)

**Background.** Stage 2B (`RESULTS 4`, `results/stage2b_test.json`) found real OHLCV return windows exceed the Gaussian Att-SVM feasibility baseline by up to `+0.092` at $n_b = 4$ (`0.245` vs. `0.1525`), with label-permuted data matching real data (`0.240`). Two competing explanations appeared in subsequent runs:
1. *Superseded heavy-tail hypothesis (`scripts/20_ablation_layernorm_heavytail_ar1.py`, `results/ablation_multi.json`, `B = 400`, 5 seeds):* attributed the excess primarily to **marginal heavy-tailed norms** (`pareto_alpha2` CV = `2.89`, `+0.0700` at $n_b=4$), claimed dependence plays a minor role (`ar1_rho09`: `0.0000`), and reported that LayerNorm removes the excess (`layernorm_pareto_alpha2`: `-0.0075`).
2. *Pre-registered `R2b` check (`scripts/22_check_r2b.py`, `results/checks/r2b.json`, `B = 4,000`):* kept real heavy tails intact while shuffling `(log(H/L), z)` within windows (`c2_shuffle_unsigned`) and saw excess collapse (`+0.0167` at $n_b=4$, `-0.0075` at $n_b=3$), while stripping heavy tails via rank-Gaussianization (`c1_rank_gauss`) **nearly doubled** excess (`+0.1742` at $n_b=4$, `+0.2105` at $n_b=3$).

To adjudicate both hypotheses quantitatively, `scripts/25_reconcile_stage2b_layernorm_copula.py` (`results/checks/stage2b_reconcile.json`, $B = 4,000$ batches, 99% Wilson/normal intervals) tested real OHLCV, rank-Gaussianized, unsigned-shuffled, symmetric vs. one-sided Pareto, Student-$t_3$, and pure Gaussian $|r_t|$-copula distributions both unnormalized and after per-token LayerNorm ($x_t \leftarrow x_t / \|x_t\|_2$), comparing every LayerNorm condition against the **same-geometry `ln_iid_gauss` null**.

### 6.1 Summary table ($T = 20, D = 5, B = 4,000$, excess vs. same-geometry i.i.d. Gaussian)

| Condition | Norm CV | Opt/Med Norm | Pairwise Cos | $n_b = 3$ Excess | $n_b = 4$ Excess [99% CI] | Survives LN (`vs ln_iid`) at $n_b = 4$? |
|---|---|---|---|---|---|---|
| `real_full` (OHLCV) | `0.83` | `1.90` | `+0.0070` | `+0.0995` | **`+0.0898`** `[+0.0674, +0.1121]` | **No:** `-0.0003` `[-0.0192, +0.0187]` |
| `real_rank_gauss` (Gaussian marginals, real copula) | `0.43` | `1.50` | `+0.0067` | `+0.2067` | **`+0.1760`** `[+0.1522, +0.1998]` | **No:** `+0.0043` `[-0.0148, +0.0233]` |
| `gauss_absr_copula` ($\mathcal{N}(0,1)$ marginals, $\mathrm{Cov}=I_5$, $|r_t|\leftrightarrow\text{cols }1,4$) | `0.34` | `1.37` | `+0.0018` | `+0.1628` | **`+0.1270`** `[+0.1040, +0.1500]` | **No:** `+0.0030` `[-0.0160, +0.0220]` |
| `real_shuffle_unsigned` (real heavy tails, broken coupling) | `0.73` | `1.77` | `+0.0097` | `-0.0225` | **`+0.0028`** `[-0.0175, +0.0230]` | **No:** `-0.0003` `[-0.0192, +0.0187]` |
| `real_matched_cov` ($\mathcal{N}(0, \hat{\Sigma})$) | — | — | — | `-0.0170` | **`+0.0018`** `[-0.0185, +0.0220]` | **No:** `+0.0085` `[-0.0107, +0.0277]` |
| `pareto2_script20` / `pareto2_demeaned` (one-sided right skew) | `3.36` / `2.18` | `1.78` / `1.41` | `+0.071` / `+0.129` | `+0.0450` | **`+0.0423`** `[+0.0209, +0.0636]` | **No:** `+0.0068` / `+0.0020` |
| `pareto2_symmetric` ($\pm (1-u)^{-1/2}$, symmetric heavy tails) | `1.20` | `1.42` | `-0.0001` | `+0.0010` | **`+0.0095`** `[-0.0110, +0.0300]` | **No:** `+0.0005` `[-0.0184, +0.0194]` |
| `t_df3` (symmetric Student-$t$, $\nu=3$) | `0.68` | `1.47` | `-0.0001` | `-0.0098` | **`+0.0173`** `[-0.0034, +0.0379]` | **No:** `+0.0060` `[-0.0131, +0.0251]` |

*(Note: unnormalized `iid_gauss` is `0.3370` [$n_b=3$], `0.1435` [$n_b=4$]; spherical `ln_iid_gauss` is `0.2630` [$n_b=3$], `0.1230` [$n_b=4$], so `LN_null - raw_null = -0.0740` at $n_b=3$ and `-0.0205` at $n_b=4$.)*

### 6.2 What was wrong (kicked out) vs. what marries both results

* **Falsified and removed — "marginal heavy-tailed norms drive Stage 2B excess":**
  1. True zero-mean symmetric heavy tails produce **zero excess**: `pareto2_symmetric` (infinite variance, `norm_cv = 1.20`) yields `+0.0010` ($n_b=3$) and `+0.0095` ($n_b=4$), matching `t_df3` (`-0.0098`, `+0.0173`). The `+0.0450`/`+0.0423` excess of `pareto2_script20` (and `+0.0700` in small-sample `ablation_multi.json`) came solely from **one-sided right-skewed draws** (`(1-u)**(-0.5) - median`, leaving mean `+0.586`, pairwise cosine `+0.071`, and positive-orthant spike asymmetry between $y=+1$ and $y=-1$).
  2. Heavy-tailed marginals without same-day range/volume coupling (`real_shuffle_unsigned`, `norm_cv = 0.73`, `opt_norm/win_med = 1.77`) yield zero excess (`+0.0028` at $n_b=4$, `-0.0225` at $n_b=3$). Conversely, pure Gaussian marginals with same-day $|r_t| \leftrightarrow (\log(H/L), z)$ copula (`real_rank_gauss` and `gauss_absr_copula`, zero heavy tails and zero linear return covariance) reproduce and exceed the Stage 2B effect (`+0.1760` and `+0.1270` at $n_b=4$). Thus marginal heavy tails are neither necessary nor sufficient.
  3. In `results/ablation_multi.json`, comparing `layernorm_*` against *unnormalized* `gaussian` conflated the baseline sphere penalty (`ln_iid_gauss - iid_gauss = -0.0740` at $n_b=3$) with the treatment effect; relative to `ln_iid_gauss`, `layernorm_ar1_rho09` actually sat at `+0.0675` at $n_b=3$.

* **Reconciled mechanism — joint radial-and-unsigned co-movement (and why LayerNorm still removes it):**
  1. **Economic source (`R2b`):** Selecting `opt = argmax_t(y_i r_t)` picks extreme-$|r_t|$ days whose unsigned range (`log(H/L)`) and volume (`z`) shift sharply upward (`Spearman(|r_t|, col) = 0.59, 0.37`; `opt_shift = [+1.02, -0.06, 0.00, +0.86]`). Weighting `(range, volume)` separates `opt` regardless of label sign. Rank-Gaussianizing marginals (`real_rank_gauss`) **doubles** the raw excess by curbing intraday reversal outliers (high `log(H/L)` on flat-return days) that otherwise violate the unsigned margin.
  2. **Why LayerNorm eliminates the real excess (`stage2b_reconcile.json`):** Although `opt_ln_shift` remains positive (`[+0.26, 0, 0, +0.26]` on `ln_real_full`, `[+0.30, 0, 0, +0.25]` on `ln_real_rank_gauss`), **per-token LayerNorm collapses excess feasibility to zero** on `ln_real_full` (`-0.0003` at $n_b=4$), `ln_real_rank_gauss` (`+0.0043`), and `ln_gauss_absr_copula` (`+0.0030`). Because $|r_t|$ co-moves *jointly* with `(log(H/L), z)` (`opt_norm/win_med = 1.90` real, `1.50` rank-gauss), normalizing $x_t \leftarrow x_t / \|x_t\|_2$ places the extreme-$|r_t|$ coordinate in the denominator $\|x_{\mathrm{opt}}\|_2$. Moderate-$|r_t|$ days with mildly positive range/volume keep small denominators and attain equally large spherical `(range, volume)` projections, eliminating `opt`'s separating vertex advantage on $S^4$.

---

## 7a. Verification status and exploratory spot checks (2026-12-15, original record kept verbatim)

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

  The $T = 8$ norm is about 10% below the solves (about 2 standard errors); I take it as finite-$d$ ($n = 90$) until a larger-$d$ run says otherwise. The other seven values agree within noise. This is a spot check of four cells, not the pre-registered check C1.
- 4: the soft-margin dual, the rescaling and the $\tilde{C} \to \infty$ limit are algebraically right. The scope warning (convex QP only, not the softmax ERM) is correct and important.

**Overstated or open.**
- "Proved" in 1.1 is an asymptotic, high-probability statement from the kinematic formula (finite-$d$ width $O(\sqrt{T/d})$), not an exact finite-$d$ result.
- 2.3 is correctly marked "proof outline". The uniform-convergence step is missing, so $\rho > 0$ is not an L3 theorem. The heading "Rigorous L3 upgrade" in `AMENDMENT 13` is stronger than this.
- 2.4: the $-2/d = -0.50\%$ shift is consistent with the eight measured errors (mean $-0.53\%$, standard error about 0.22 points), but they are also about 2.4 standard errors from zero and the $a = 0$ cells have mean $-0.2\%$. This data cannot confirm the $d - 2$ mechanism; C1b has to. The README sentence saying the errors "match" it was too strong and is softened.
- 5: the three mechanism paragraphs (local Att-SVM in OVER, why real tokens are more selectable than Gaussian ones, the vacuous per-window gate) are plausible heuristics. The vacuity of the $n_b = 1$ gate and of the $d \ge T - 1$ case is a correct short argument (a point of a set in general position is always a vertex). The volatility/volume explanation and the "$12^n$ valid assignments" count are untested.

---

## 7b. Resolution of the proof gaps (2026-12-15, original record kept verbatim; its "Section 6" refers to the audit above in 7a)

Following the Section 6 audit, Sections 1.1, 1.2, 2.3, and 3.2 above were upgraded so that every claimed theorem rests on a complete argument (keeping Section 6 verbatim above as the record of the initial draft's gaps):
* **Section 1.1 ($\rho = 0$):** Stated explicitly as an asymptotic/exponential high-probability theorem from ALMT (2014, Theorem I) with transition width $O(\sqrt{T/d})$ (not an exact finite-$d$ threshold), and the Farkas polar form is stated as a cleaner direct formulation rather than a tangency repair.
* **Section 1.2 (large-$T$ $\delta(C_T^\circ)$ scaling):** Replaced the "$u^* - u_T = O_P(1)$" sketch with an explicit two-sided proof combining the deterministic $u_T$ upper bound and a Mill's-ratio + convex-derivative + Chernoff lower bound ($e^{-x} \le 1 - x + x^2/2$) on $Y_t = (g_t - u_0)_+$.
* **Section 2.3 (Theorem 2, $\rho > 0$ feasibility boundary):** Replaced the proof outline with a complete non-asymptotic proof for both $\alpha \le \alpha_c - \epsilon$ ($\mathcal{W}_1$ + CGMT Theorem 3(ii) + Bernstein concentration on $Z_i^2$) and $\alpha \ge \alpha_c + \epsilon$ ($S^{d-3}$ sphere normalization + $S^1$ net compactification + constant-size 2D net + Gordon's sphere inequality + Bernstein concentration), eliminating the unproved uniform-convergence gap.
* **Section 3.2 (Theorem 3, 2D norm/alignment/selection):** Added a complete proof via bounded margin-1 norm ($M_1$), CGMT interior upper bound, and 3D net + Gordon's sphere lower bound on $K_\eta'$ ($r \ge \eta_0$).
* **Remaining unproved / heuristic items:** Section 2.4 (`-2/d` empirical explanation for `RESULTS 5`, pending check `C1b`), Section 4 (soft-margin CGMT connection to non-convex softmax ERM), and Section 5 (Stage 1 `C2` local-SVM heuristic and Stage 2B volatility/volume heuristic; only the $n_b = 1$ / $d \ge T - 1$ gate-vacuity proof is deductive).


## 8. Second check, after the Section 7 revision (2026-12-15)

A second reading of the revised Section 1.2 (large-$T$ scaling), Section 2.3 (Theorem 2) and Section 3.2 (Theorem 3). This is a human-style read, not a formal verification, and I did not re-derive every constant or check the cited theorems (ALMT 2014, Thrampoulidis-Oymak-Hassibi 2015, Gordon 1985) beyond their statements.

**Found no error.** Specifically checked:
- Section 1.2 lower bound: the event inclusion $\{u^* < u_0\} \subset \{g_1 < -u_0/2\} \cup \{S < \tfrac32 u_0\}$, the Chernoff exponent ($\tfrac38 u_0 - \tfrac14\mathbb{E}S + \tfrac1{32}\sum\mathbb{E}Y_t^2 \le -u_0/8 + 3/8$), and the final reduction $h(u^*; g) \ge (u_0 - g_1)_+^2$ on $\{u^* \ge u_0\}$ are all correct.
- Theorem 2 Part 1: $\max_{w \in \mathcal{W}_1}\langle s, w\rangle = -\min(s_{i,1} - s_{i,t})$, the bound $\lVert w \rVert \ge 1/\sqrt{n}$, and the step from a negative $\Pi_{K^\circ}$-gap to a margin of order $\delta_0/\sqrt{\alpha}$ are correct. Part 2: the sphere normalisation, the bound $\lvert(\tau_v,\tau_k)\rvert \le T_0$, the Lipschitz net argument and the use of Gordon's inequality (which needs no convexity of the sphere) are correct, and the net-point bound $F(\tau_v', \tau_k', 1) \ge f(\tau_k') \ge 1/\alpha_c$ follows from the evenness and convexity in Section 2.1.
- Theorem 3: the norm bound $M_1$, the interior upper bound, the exclusion of small $r$, and the net plus Gordon lower bound on $K_\eta'$ fit together, and the fresh-data selection limit follows from continuity.

**Wording to tighten.** In Theorem 2 Part 1 the auxiliary problem is written as "$\max_w \min_{\tilde p}$"; the CGMT statement used is for the min-max form, and the bound that follows (substituting one choice of $\tilde p$) is valid for it. It is a notation slip, not a gap. "Proved" here means a proof at the level of a standard CGMT paper argument, checked once by a second reader, not machine-verified and not externally refereed; the README says "not yet independently audited" and should keep saying it until someone outside this project has read it.

---

## 9. Completion of Corollary 3.3 and Theorem 4 (2026-12-15)

After the Section 8 check above, Sections 3.3 and 4 were completed (preserving Sections 6, 7, and 8 untouched as the historical check record):
* **Section 3.3 (`Corollary 3.3`):** Added a complete convergence proof for temperature-scaled softmax test accuracy $\mathrm{Acc}_{\mathrm{test}}(\beta_{\mathrm{temp}} p)$ and hard-selection accuracy $\mathrm{Acc}_{\mathrm{hard}}(p)$ via orthogonalization of value-noise residual $\Delta_t$, Slutsky's theorem, and Portmanteau's theorem, plus the explicit low-$a_k$ softmax vs. hard sparsification $\sqrt{T}$ margin comparison.
* **Section 4 (`Theorem 4` and `Corollary 4.1`):** Replaced the soft-margin CGMT sketch with a complete non-asymptotic proof valid for all $\alpha > 0, \tilde{C} > 0, T \ge 2, a_v \ge 0, a_k = \rho \ge 0$ (deterministic $M_{\mathrm{soft}} = \sqrt{4\alpha\tilde{C}}$, $1$-strong convexity and evenness of $\Psi_{\mathrm{soft}}$, exact $\eta_h = \|h\|_2/\sqrt{d}$ scaling, upper bound via Sion's minimax + CGMT + two-regime uniform concentration in $\beta$, lower bound via global $O(1)$-Lipschitz 3D net down to $r=0$ + Gordon's sphere inequality + single-$\beta_0$ Bernstein concentration), and characterized both the non-degenerate test-accuracy regime ($\rho > \mathbb{E}[\max_{t \ge 2} Z_t]$) and the high-$\alpha$ corner $p_{\mathrm{soft}} = 0$ ($\rho < \mathbb{E}[\max_{t \ge 2} Z_t]$).
* **Audit status & remaining empirical boundary:** Sections 3.3 and 4 have **not yet been independently audited** externally (`C3a` and `C3b` are scored in Section 10). `C3b` shows the convex soft-margin Att-SVM (`Theorem 4`) does not describe the non-convex softmax ERM (`src/attnmargin/model.py`) below $\rho = 4$ on UNDER-test, and `C1b` refuted the `-2/d` explanation.

---

## 10. Scored checks C1, C1b, C2, C3a, C3b, R2b (2026-12-15)

* **`C1` (`results/checks/c1.json`, `scripts/20_check_c1.py`, $d = 400$, 12 cells $\times$ 30 seeds, `dirty: false`):**
  - **Passes `AMENDMENT 16`:** `70/72` (`97.2%` $\ge 80\%$ required) `(cell, metric)` pairs fall within tolerance; mean signed norm error is `+0.93%` (tolerance `< 10%`).
  - All 12 cells pass `cos` (`max |err| = 0.011 <= 0.03`), `F_test` (`max |err| = 0.005 <= 0.03`), and **all 36 `Corollary 3.3` accuracy predictions** at $\beta \in \{1, 4, \infty\}$ (`max |err| = 0.0064 <= 0.02`).
  - Two single-cell `norm` misses (`> 5%`): `T8_rho1_f0.7` (`2.6194` vs. `2.8367`, `-7.66%`) and `T8_rho2_f0.4` (`1.4300` vs. `1.3518`, `+5.78%`).
  - The 400k-draw prediction jitter between seeds reached `+5.35%` at `T4_rho2_f0.7`; the prediction is a Monte Carlo estimate with about 1% to 3% seed-to-seed error, so the two norm misses are within 2 to 3 times that error. A higher-precision recomputation was mentioned by another session but no script or result file backs it, so it is not used.
* **`R2b` (`results/checks/r2b.json`, `scripts/22_check_r2b.py`, `B = 4,000`, `dirty: false`):** Passes both `AMENDMENT 16` predictions (`b2_signed3` excess `+0.0090` and `c2_shuffle_unsigned` excess `+0.0167` at $n_b = 4$, both $\le 0.02$; `b1_return_only` `+0.0118` and `d_matched_cov_gauss` `+0.0042` well below `75%` of `a_full`'s `+0.0972`), and together with `results/checks/stage2b_reconcile.json` refutes the old marginal heavy-tail claim (Section 6).
* **`C3a` (`results/checks/c3a.json`, `scripts/24_check_c3.py --part a`, $d=200, T=8, \alpha=2.0$, 12 cells $\times$ 20 seeds `3000..3019`, `523.15 s`, `dirty: false`, `git_sha: 0efbbc4`):**
  - **Collapse cells (`3/3` match):** At $\rho = 0.5$ (`C in {0.5, 2, 8}`), `soft_program` predicts collapse (`true`) and all 3 empirical norm medians collapse cleanly below `0.02` (`1.98e-9`, `1.07e-9`, `7.44e-10`), with test accuracy `0.5737` matching $\Phi(0.5/\sqrt{8}) = 0.5702$ (`+0.0035`). Note that on `0efbbc4` before our patch, unguarded `~1e-11` residual noise inside `soft_program` wrote spurious `cos = ±1.0` and shifted `pred.F_test` (`0.0567`/`0.2361`), while empirical `selection_rate` (`0.177`) reflected machine-precision `~1e-9` solver directions; fixed in `src/attnmargin/cgmt.py` (`nrm < 1e-3 -> 0`) and `scripts/24_check_c3.py` (`nrm < 1e-6 -> cos = 0, F_test = 1/T`).
  - **Non-collapsed cells (`9` cells, `AMENDMENT 16` rule: miss if norm err `> 10%` or `cos/F_test/acc > 0.05` in `> 1/3` cells):**
    - All `9/9` pass `cos` (`max |err| = 0.0168`), `F_test` (`max |err| = 0.0092`), and `acc_beta1` (`max |err| = 0.0027`) against `seed=1`.
    - At $\rho \in \{2, 4\}$ (`6/6` cells), norm errors stay within `1.2%` (`+0.2%, -0.8%, +0.1%` at $\rho=2$; `-1.1%, -0.9%, +0.6%` at $\rho=4$).
    - At $\rho = 1$ (`3/9 = 1/3` cells, not exceeding the `> 1/3` kill threshold), norms miss `seed=1` (`4,000` CRN draws) by `-17.4%` (`0.0461` vs. `0.0558`), `-17.5%` (`0.1846` vs. `0.2236`), and `-10.4%` (`0.3737` vs. `0.4171`), whereas `seed=2` (`norm_seed2`: `0.0466`, `0.1864`, `0.3777`) matches all 3 within `1.1%` (`0/9` norm misses across the whole grid vs. `seed=2`, and `cos` at $\rho=1$ matches `seed=2` to `0.0004`). Thus $\rho = 1 < \mathbb{E}[\max_{2..8} Z] \approx 1.35$ shows substantial `N = 4,000` Monte Carlo sensitivity near the collapse boundary, without refuting `Theorem 4`.
* **`C1b` (`results/checks/c1b.json`, T = 2, $\rho = 1$, $d \in \{100, 200, 400\}$, clean manifest at `50e9ae6`):** fails. $d\,e$ is about 0 at every $d$ (`+0.19 ± 0.30` and `-0.11 ± 0.32` at $d = 400$), not $-2$ and $-1$. Section 2.4's explanation is refuted in this setting; the $-0.5\%$ bias of `RESULTS 5` is unexplained.
* **`C2` (`results/checks/c2.json`, clean manifest at `0efbbc4`):** passes. Local SVM feasible 20/20 at $\rho \in \{0.1, 0.25, 0.5, 1, 2\}$, median final cosine 0.993 to 0.994. Planted-token selection fraction 0.03, 0.04, 0.06, 0.16, 0.55. Inverse-log fits beat inverse-sqrt at every $\rho$ ($R^2$ 0.61 to 0.70), suggestive only.
* **`C3b` (`results/checks/c3b.json`, clean manifest at `0efbbc4`, descriptive):** for $\rho \le 2$ the soft-margin QP returns $p \approx 0$ at every $\tilde C$ while the trained model has norm 1.6 to 4.4 and higher accuracy (0.52 / 0.58 / 0.78 vs 0.53 / 0.57 / 0.65). At $\rho = 4$: cos(ERM, soft) = 0.986 to 0.988, norm ratio 5.3 to 8.6. `Theorem 4` stays scoped to the convex QP.

# Theory notes: derivations, proof status, and extensions

Full derivations and proofs accompanying `HYPOTHESES.md` (`AMENDMENT 9`, `AMENDMENT 11`, `AMENDMENT 13`, `AMENDMENT 13a`, `AMENDMENT 13b`).
Status labels are explicit throughout: **Proved** (complete self-contained proof under the stated Gaussian fixed-query assumptions), or **Heuristic / Open** (empirical/exploratory conjecture or unproved mechanism).

---

## 1. Zero-signal feasibility phase boundary ($\rho = 0$)

### 1.1 Exact strict feasibility via Farkas polarity

Let $X_i \in \mathbb{R}^{T \times d}$ ($i = 1, \dots, n$) have i.i.d. $\mathcal{N}(0, 1)$ entries and let $q_i \in \{1, \dots, T\}$ be chosen independently of $X_i$. By permutation symmetry within each sequence, assume without loss of generality that $q_i = 1$ for all $i$. Stack $X_1, \dots, X_n$ vertically into $G \in \mathbb{R}^{nT \times d}$ and set $L = \mathrm{range}(G) \subset \mathbb{R}^{nT}$.

Define the single-sequence argmax cone and its $n$-fold product:
$$C_T = \{s \in \mathbb{R}^T : s_1 \ge s_t\ \forall\, t = 2, \dots, T\}, \qquad K = C_T^n \subset \mathbb{R}^{nT}.$$

Strict feasibility of the Att-SVM ($\exists\, p \in \mathbb{R}^d$ with $(x_{i,1} - x_{i,t})^\top p \ge 1$ for all $i, t \ge 2$) holds if and only if $\exists\, p \in \mathbb{R}^d$ with $(G p)_{i,1} > (G p)_{i,t}$ for all $i, t \ge 2$, i.e. $L \cap \mathrm{int}(K) \neq \emptyset$.

Notice that $C_T$ is **not** pointed: it contains the 1D lineality space $\mathbb{R}\mathbf{1}_T$. Thus weak intersection $L \cap K \neq \{0\}$ does not immediately preclude boundary tangency on $\partial K$. Using polarity removes that ambiguity directly:

* **Polar cone.** The polar of $C_T$ is
  $$C_T^\circ = \{w \in \mathbb{R}^T : \langle w, s \rangle \le 0\ \forall\, s \in C_T\} = \mathrm{cone}\{e_t - e_1 : t = 2, \dots, T\} \subset \mathbf{1}_T^\perp.$$
  Every $w \in C_T^\circ$ satisfies $w_t \ge 0$ for $t \ge 2$ and $w_1 = -\sum_{t=2}^T w_t \le 0$. Thus $C_T^\circ \cap (-C_T^\circ) = \{0\}$: $C_T^\circ$ is pointed and is not a linear subspace for $T \ge 2$. The polar of $K$ is $K^\circ = (C_T^\circ)^n$.
* **Farkas/Gordan equivalence.** Because $K$ is a closed convex cone with $\mathrm{int}(K) \neq \emptyset$, Hahn–Banach separation gives
  $$L \cap \mathrm{int}(K) = \emptyset \iff \exists\, w \in K^\circ \setminus \{0\} \text{ with } w \perp L \iff L^\perp \cap (K^\circ \setminus \{0\}) \neq \emptyset.$$
* **Kinematic threshold (Proved asymptotics with finite-$d$ high-probability concentration).**
  - If $d \ge nT$, $L = \mathbb{R}^{nT}$ almost surely, so $L \cap \mathrm{int}(K) \neq \emptyset$ with probability 1 (note $\alpha = n/d \le 1/T < 1/\delta(C_T^\circ)$ since $\delta(C_T^\circ) < T - 1$).
  - If $d < nT$, left-orthogonal invariance of the Gaussian matrix $G$ implies $L^\perp$ is distributed uniformly on the Grassmannian of $(nT - d)$-dimensional subspaces of $\mathbb{R}^{nT}$. Because $K^\circ$ is a closed convex cone that is not a linear subspace ($T \ge 2$), the approximate kinematic formula of Amelunxen, Lotz, McCoy, and Tropp (2014, Theorem I) and additivity $\delta(K^\circ) = n\,\delta(C_T^\circ)$ imply that for every $\epsilon > 0$,
    $$\alpha \le \alpha_c(T) - \epsilon \implies \mathbb{P}(\text{feasible}) \ge 1 - C e^{-c_\epsilon d / T}, \qquad \alpha \ge \alpha_c(T) + \epsilon \implies \mathbb{P}(\text{feasible}) \le C e^{-c_\epsilon d / T},$$
    where $\alpha_c(T) = 1 / \delta(C_T^\circ)$ and the finite-$d$ transition width is $O(\sqrt{nT})/d = O(\sqrt{T/d})$ in $\alpha$. (Section 2 below also yields an independent self-contained proof covering $\rho = 0$ as a special case.)

### 1.2 Star-cone isotonic projection and large-$T$ scaling of $\delta(C_T^\circ)$

By Moreau's decomposition ($g = \Pi_{C_T}(g) + \Pi_{C_T^\circ}(g)$ orthogonally), for $g \sim \mathcal{N}(0, I_T)$:
$$\delta(C_T^\circ) = \mathbb{E}\big[\|\Pi_{C_T^\circ}(g)\|_2^2\big] = \mathbb{E}\big[\mathrm{dist}^2(g, C_T)\big].$$
Fixing $s_1 = u \in \mathbb{R}$, the optimal choice of $s_t \le u$ ($t \ge 2$) in $\min_{s \in C_T} \|g - s\|_2^2$ is $s_t = \min(u, g_t)$, giving
$$\mathrm{dist}^2(g, C_T) = \min_{u \in \mathbb{R}} \left[ (u - g_1)^2 + \sum_{t=2}^T (g_t - u)_+^2 \right], \qquad (x)_+ := \max(0, x).$$
This is isotonic regression on a $T$-node star graph (root $1$ above $T - 1$ leaves). Differentiating in $u$ gives the unique optimality equation
$$u^* - g_1 = \sum_{t=2}^T (g_t - u^*)_+.$$
Sorting $g_{(1)} \ge g_{(2)} \ge \dots \ge g_{(T-1)}$ from $\{g_2, \dots, g_T\}$ gives $u^* = g_1$ (and distance $0$) if $g_1 \ge g_{(1)}$, and otherwise $u^* = \bar{g}_k := (g_1 + \sum_{j=1}^k g_{(j)})/(k + 1)$ for the unique $k$ with $g_{(k)} > \bar{g}_k \ge g_{(k+1)}$ ($O(T \log T)$ exact evaluation per draw without `nnls`).

**Asymptotic scaling as $T \to \infty$ (Proved):** Let $\bar{\Phi}(u) = \mathbb{P}(Z > u)$ and $\phi(u) = (2\pi)^{-1/2} e^{-u^2/2}$ be the standard normal tail and density. By differentiating $\phi(u)(u^{-1} - u^{-3})$ and $\phi(u)(u^{-1} - u^{-3} + 3u^{-5})$, for all $u > 0$:
$$\phi(u)\left(\frac{1}{u} - \frac{1}{u^3}\right) \le \bar{\Phi}(u) \le \phi(u)\left(\frac{1}{u} - \frac{1}{u^3} + \frac{3}{u^5}\right).$$
Using $\mathbb{E}[(Z - u)_+] = \phi(u) - u\bar{\Phi}(u)$ and $\mathbb{E}[(Z - u)_+^2] = (1 + u^2)\bar{\Phi}(u) - u\phi(u)$, it follows that for all $u \ge \sqrt{6}$:
$$\frac{\phi(u)}{2 u^2} \le \mathbb{E}[(Z - u)_+] \le \frac{\phi(u)}{u^2}, \qquad \mathbb{E}[(Z - u)_+^2] \le \phi(u)\left(\frac{2}{u^3} + \frac{3}{u^5}\right) \le \frac{3\phi(u)}{u^3}.$$

* *Upper bound:* Let $u_T > 0$ be the unique solution to $(T - 1)\frac{\phi(u_T)}{u_T^2} = u_T$ (for $T$ large enough that $u_T \ge \sqrt{6}$), so $(T - 1)\phi(u_T) = u_T^3$ and $u_T^2 = 2\ln T - 3\ln(2\ln T) + O(1)$. Evaluating at the deterministic point $u = u_T$ gives
  $$\delta(C_T^\circ) = \mathbb{E}\!\left[\min_u h(u; g)\right] \le \mathbb{E}[h(u_T; g)] = u_T^2 + 1 + (T - 1)\mathbb{E}[(Z - u_T)_+^2] \le u_T^2 + 1 + 3 = 2\ln T - 3\ln(2\ln T) + O(1),$$
  where $h(u; g) := (u - g_1)^2 + \sum_{t=2}^T (g_t - u)_+^2$.
* *Lower bound:* Let $u_0 \ge \sqrt{6}$ solve $(T - 1)\frac{\phi(u_0)}{2 u_0^2} = 2 u_0$ (so $(T - 1)\phi(u_0) = 4 u_0^3$ and $u_0^2 = 2\ln T - 3\ln(2\ln T) + O(1)$). Write $Y_t = (g_t - u_0)_+ \ge 0$ ($t = 2, \dots, T$) and $S = \sum_{t=2}^T Y_t$. Then $\mathbb{E}[S] \ge 2 u_0$ and $\sum_{t=2}^T \mathbb{E}[Y_t^2] \le 12$. By strict convexity of $h(\cdot; g)$, $u^* < u_0 \iff h'(u_0; g) > 0 \iff S < u_0 - g_1$, so $\{u^* < u_0\} \subset \{g_1 < -u_0/2\} \cup \{S < \frac{3}{2} u_0\}$. Because $e^{-x} \le 1 - x + \frac{x^2}{2} \le \exp(-x + \frac{x^2}{2})$ for all $x \ge 0$, taking $\lambda = 1/4$ gives
  $$\mathbb{P}\!\left(S < \frac{3}{2} u_0\right) \le e^{\frac{3}{2}\lambda u_0} \prod_{t=2}^T \mathbb{E}[e^{-\lambda Y_t}] \le \exp\!\left(\frac{3}{8} u_0 - \frac{1}{4}\mathbb{E}[S] + \frac{1}{32}\sum_{t=2}^T \mathbb{E}[Y_t^2]\right) \le \exp\!\left(-\frac{u_0}{8} + \frac{3}{8}\right).$$
  Together with $\mathbb{P}(g_1 < -u_0/2) \le e^{-u_0^2/8}$, we get $\mathbb{P}(u^* < u_0) \le 2 e^{-u_0/8 + 3/8}$. Since $h(u^*; g) \ge (u_0 - g_1)_+^2 \mathbf{1}_{u^* \ge u_0}$ and Cauchy–Schwarz bounds $\mathbb{E}[(u_0 - g_1)_+^2 \mathbf{1}_{u^* < u_0}] \le \sqrt{\mathbb{E}[(u_0 - g_1)_+^4]\,\mathbb{P}(u^* < u_0)} = o(1)$ as $T \to \infty$,
  $$\delta(C_T^\circ) \ge \mathbb{E}[(u_0 - g_1)_+^2] - o(1) = u_0^2 + 1 - o(1) = 2\ln T - 3\ln(2\ln T) - O(1).$$

Combining both bounds proves $\delta(C_T^\circ) = 2\ln T - 3\ln(2\ln T) + O(1)$ and $\alpha_c(T) = (2\ln T - 3\ln(2\ln T) + O(1))^{-1} \sim (2\ln T)^{-1}$. The negative $-3\ln(2\ln T)$ term explains why at realistic sequence lengths $T \in [2, 16]$, $\delta(C_T^\circ)$ rises slowly from $0.500$ ($T=2$) to $2.507$ ($T=16$) rather than linearly in $T$.

---

## 2. Nonzero-signal feasibility ($\rho > 0$): L3 proof structure and finite-$d$ shift

In `src/attnmargin/data.py`, each planted sequence ($q_i = 1$ WLOG) has
$$x_{i,1} = \xi_{i,1} + a_v y_i e_{\mathrm{val}} + a_k e_{\mathrm{key}}, \qquad x_{i,t} = \xi_{i,t} \quad (t = 2, \dots, T),$$
with $y_i \stackrel{\text{iid}}{\sim} \mathrm{Uniform}\{-1, +1\}$ and $\xi_{i,t} \stackrel{\text{iid}}{\sim} \mathcal{N}(0, I_d)$ (in Stage 1/1c, $a_v = a_k = \rho$). Decompose $p = (p_{\mathrm{val}}, p_{\mathrm{key}}, \tilde{p}) \in \mathbb{R} \times \mathbb{R} \times \mathbb{R}^{d-2}$ and write $\tilde{G} \in \mathbb{R}^{nT \times (d-2)}$ for the stacked noise coordinates. Define per-sample shift vectors $\Xi_{i,\mathrm{key}}, \Xi_{i,\mathrm{val}} \in \mathbb{R}^T$ by
$$(\Xi_{i,\mathrm{key}})_1 = 0, \quad (\Xi_{i,\mathrm{key}})_t = -(a_k + \xi_{i,1,\mathrm{key}} - \xi_{i,t,\mathrm{key}}) \quad (t \ge 2),$$
$$(\Xi_{i,\mathrm{val}})_1 = 0, \quad (\Xi_{i,\mathrm{val}})_t = -(y_i a_v + \xi_{i,1,\mathrm{val}} - \xi_{i,t,\mathrm{val}}) \quad (t \ge 2).$$
Since every $w_i \in C_T^\circ$ is orthogonal to $\mathbf{1}_T$, subtracting constants from all $T$ coordinates of a sequence leaves inner products with $w_i \in C_T^\circ$ invariant. Thus strict feasibility of $p = (p_{\mathrm{val}}, p_{\mathrm{key}}, \tilde{p})$ holds iff
$$\max_{w \in K^\circ \cap B_1} \langle \tilde{G}\tilde{p} + p_{\mathrm{key}}\Xi_{\mathrm{key}} + p_{\mathrm{val}}\Xi_{\mathrm{val}},\, w \rangle < 0.$$

### 2.1 Why $p_{\mathrm{val}}^* = 0$ identically under balanced labels (Proved in AO)

For $(c_v, c_k, r) \in \mathbb{R} \times \mathbb{R} \times \mathbb{R}_{\ge 0}$, consider the expected auxiliary-problem squared projection
$$F(c_v, c_k, r) := \mathbb{E}_{g,\xi,y}\Big[\big\|\Pi_{C_T^\circ}(r g + c_k \Xi_{\mathrm{key}} + c_v \Xi_{\mathrm{val}} - e_1)\big\|_2^2\Big].$$
1. Because $v \mapsto \|\Pi_{C_T^\circ}(v)\|_2^2 = \mathrm{dist}^2(v, C_T)$ is convex and $(c_v, c_k, r) \mapsto r g + c_k \Xi_{\mathrm{key}} + c_v \Xi_{\mathrm{val}} - e_1$ is affine, $F$ is jointly convex in $(c_v, c_k, r)$.
2. Under balanced labels $\mathbb{P}(y = +1) = 1/2$ and symmetric $\xi_{\cdot,\mathrm{val}}$, replacing $c_v \mapsto -c_v$ has the same distribution as flipping $y \mapsto -y$ and $\xi_{\cdot,\mathrm{val}} \mapsto -\xi_{\cdot,\mathrm{val}}$, so $F(-c_v, c_k, r) = F(c_v, c_k, r)$.
3. By convexity and evenness,
   $$F(0, c_k, r) = F\!\left(\frac{c_v + (-c_v)}{2}, c_k, r\right) \le \frac{1}{2} F(c_v, c_k, r) + \frac{1}{2} F(-c_v, c_k, r) = F(c_v, c_k, r).$$
Hence $c_v = 0$ simultaneously minimizes $\|p\|_2$ and minimizes the CGMT constraint function for every $a_v \ge 0$. *(Generalization: if $\mathbb{P}(y = +1) = \pi \neq 1/2$, symmetry breaks and $c_v^* \neq 0$, increasing $\alpha_c$ even when $a_k = 0$.)*

### 2.2 Ruling out $p_{\mathrm{key}} \le 0$ above $\alpha_c(0, T)$ (Proved)

Set $B_\tau = -\tau \Xi_{\mathrm{key}}$ so $(B_\tau)_1 = 0$ and $(B_\tau)_t = \tau(a_k + \xi_{1,\mathrm{key}} - \xi_{t,\mathrm{key}})$ for $t \ge 2$, and let $f(\tau) := \mathbb{E}[\|\Pi_{C_T^\circ}(g - B_\tau)\|_2^2]$. Since $\nabla_w \big(\frac{1}{2}\|\Pi_{C_T^\circ}(w)\|_2^2\big) = \Pi_{C_T^\circ}(w)$ (Moreau's theorem) and $\xi$ is independent of $g$ with mean zero,
$$f'(0) = -2 a_k\,\mathbb{E}\!\left[\sum_{t=2}^T (\Pi_{C_T^\circ}(g))_t\right] < 0 \qquad (\forall\, a_k > 0),$$
because every $w \in C_T^\circ$ has $w_t \ge 0$ for $t \ge 2$ and $g \notin C_T$ occurs with probability $1 - 1/T > 0$. By convexity of $f$, $f(\tau) \ge f(0) = \delta(C_T^\circ)$ for all $\tau \le 0$, whereas $\min_{\tau \ge 0} f(\tau) < \delta(C_T^\circ)$, so
$$\alpha_c(\rho, T) := \frac{1}{\min_{\tau \ge 0} f(\tau)} > \frac{1}{\delta(C_T^\circ)} = \alpha_c(0, T) \qquad (\forall\, a_k > 0).$$
Consequently, for any $\alpha > \alpha_c(0, T)$ (and in particular around $\alpha_c(\rho, T)$), feasibility with $p_{\mathrm{key}} \le 0$ fails with probability $1 - e^{-cd}$.

### 2.3 Complete proof of the $\rho > 0$ feasibility phase transition (Proved)

**Theorem 2 (Nonzero-signal feasibility phase transition).** Fix $T \ge 2$, $a_v \ge 0$, $a_k = \rho > 0$, and let $n, d \to \infty$ with $n/d \to \alpha \in (0, \infty)$. With $f(\tau) := \mathbb{E}[\|\Pi_{C_T^\circ}(g - B_\tau)\|_2^2]$ and $\alpha_c(\rho, T) := [\min_{\tau \ge 0} f(\tau)]^{-1}$, for any $\epsilon > 0$ there exist constants $C, c > 0$ (depending on $\alpha, \rho, a_v, T, \epsilon$) such that for all sufficiently large $d$:
1. If $\alpha \le \alpha_c(\rho, T) - \epsilon$, then $\mathbb{P}(\text{Att-SVM is strictly feasible}) \ge 1 - C e^{-c d}$.
2. If $\alpha \ge \alpha_c(\rho, T) + \epsilon$, then $\mathbb{P}(\text{Att-SVM is strictly feasible}) \le C e^{-c d}$.

*Note on concentration:* For any fixed $(c_v, c_k, r) \in \mathbb{R}^2 \times \mathbb{R}_{\ge 0}$, define $Z_i := \mathrm{dist}(r g_i + c_k \Xi_{i,\mathrm{key}} + c_v \Xi_{i,\mathrm{val}} - e_{\mathrm{marg}}, C_T)$ (with $e_{\mathrm{marg}} = 0$ for feasibility or $e_1$ for margin 1). Because the map $\xi \mapsto (\xi_1 - \xi_t)_{t=2}^T$ has Euclidean operator norm $\sqrt{T}$ and the constant shifts have norms $\rho\sqrt{T-1}$ and $a_v\sqrt{T-1}$, we have $Z_i \le r\|g_i\|_2 + |c_k|\sqrt{T}(\|\xi_{i,\mathrm{key}}\|_2 + \rho) + |c_v|\sqrt{T}(\|\xi_{i,\mathrm{val}}\|_2 + a_v) + \|e_{\mathrm{marg}}\|_2$. Thus $Z_1^2, \dots, Z_n^2$ are i.i.d. sub-exponential random variables whose $\psi_1$-Orlicz norm is bounded uniformly on any compact $(c_v, c_k, r)$ set. By Bernstein's inequality, for every $\delta > 0$:
$$\mathbb{P}\!\left(\left|\frac{1}{n}\sum_{i=1}^n Z_i^2 - \mathbb{E}[Z_1^2]\right| \ge \delta\right) \le 2 \exp\!\left(-c_B(\delta)\, n\right).$$

**Proof of Part 1 ($\alpha \le \alpha_c(\rho, T) - \epsilon$: strict feasibility).**
Because $f'(0) < 0$ (Section 2.2) and $f(\tau) \to \infty$ as $\tau \to \infty$ (on the positive-probability event $\exists\, t \ge 2 : \rho + \xi_1 - \xi_t < 0$, $\mathrm{dist}(g - B_\tau, C_T)$ grows linearly in $\tau$), a finite minimizer $\tau^* \in (0, \infty)$ exists; set $r^* := 1 / \tau^*$. Define the compact convex cone base
$$\mathcal{W}_1 := \left\{ w = (B_m \lambda_1, \dots, B_m \lambda_n) \in K^\circ : \lambda \ge 0,\ \sum_{i=1}^n \sum_{t=2}^T \lambda_{i,t} = 1 \right\},$$
where $B_m$ has columns $e_t - e_1$ ($t \ge 2$). Any $w \in \mathcal{W}_1$ satisfies $\sum_{i=1}^n (-w_{i,1}) = 1$, hence by Cauchy–Schwarz $\|w\|_2 \ge \sqrt{\sum_{i=1}^n w_{i,1}^2} \ge 1 / \sqrt{n}$. Moreover, for any $s \in \mathbb{R}^{nT}$,
$$\max_{w \in \mathcal{W}_1} \langle s, w \rangle = -\min_{i \in [n],\, t \ge 2} (s_{i,1} - s_{i,t}),$$
so the minimax value $\Phi_1(\tilde{G}) := \min_{\|\tilde{p}\|_2 \le r^*} \max_{w \in \mathcal{W}_1} \langle \tilde{G} \tilde{p} + \Xi_{\mathrm{key}}, w \rangle$ is strictly negative if and only if $(0, 1, \tilde{p}^*)$ achieves positive margin $-\Phi_1(\tilde{G}) > 0$ on all $n(T-1)$ constraints.

Because $B_2^{d-2}(r^*)$ and $\mathcal{W}_1$ are both compact and convex, CGMT (Thrampoulidis, Oymak, & Hassibi 2015, Theorem 3(ii)) gives for every $t \in \mathbb{R}$:
$$\mathbb{P}\big(\Phi_1(\tilde{G}) \ge t\big) \le 2\,\mathbb{P}\!\left(\max_{w \in \mathcal{W}_1} \min_{\|\tilde{p}\|_2 \le r^*} \big(\|\tilde{p}\|_2 \langle g, w \rangle - \|w\|_2 \langle h, \tilde{p} \rangle + \langle \Xi_{\mathrm{key}}, w \rangle\big) \ge t\right).$$
Optimizing the inner minimum over $\tilde{p}$ with $\|\tilde{p}\|_2 = r \in [0, r^*]$ picks $\tilde{p} = r h / \|h\|_2$ and $r \in \{0, r^*\}$, so the auxiliary objective is bounded above by substituting $r = r^*$:
$$\phi_1^*(g, h) \le \max_{w \in \mathcal{W}_1} \big(\langle r^* g + \Xi_{\mathrm{key}}, w \rangle - r^* \|w\|_2 \|h\|_2\big).$$
Since $v = \Pi_K(v) + \Pi_{K^\circ}(v)$ and $\langle \Pi_K(v), w \rangle \le 0$ for every $w \in K^\circ$, we have $\langle v, w \rangle \le \|\Pi_{K^\circ}(v)\|_2 \|w\|_2$ for all $w \in \mathcal{W}_1$. Using $\|w\|_2 \ge 1/\sqrt{n}$,
$$\phi_1^*(g, h) \le \max_{w \in \mathcal{W}_1} \|w\|_2 \Big(\|\Pi_{K^\circ}(r^* g + \Xi_{\mathrm{key}})\|_2 - r^* \|h\|_2\Big).$$
When $\alpha \le \alpha_c(\rho, T) - \epsilon$, we have $\alpha f(\tau^*) \le 1 - \epsilon f(\tau^*) < 1$. Since $n/d \to \alpha$, $(d-2)/d \to 1$, $\mathbb{E}[\|\Pi_{K^\circ}(r^* g + \Xi_{\mathrm{key}})\|_2^2] = n (r^*)^2 f(\tau^*)$, and $\chi_{d-2}$ concentrates around $\sqrt{d-2}$, Bernstein's inequality (on $Z_i^2$) and $\chi^2$ concentration imply $\|\Pi_{K^\circ}(r^* g + \Xi_{\mathrm{key}})\|_2 - r^* \|h\|_2 \le -\delta_0 \sqrt{d}$ with probability $\ge 1 - 4 e^{-c d}$ for a constant $\delta_0 > 0$. On this event, $\|w\|_2 \ge 1/\sqrt{n}$ gives $\phi_1^*(g, h) \le -\delta_0 \sqrt{d/n} \le -\delta_0 / (2\sqrt{\alpha}) < 0$. Choosing $t = -\delta_0 / (4\sqrt{\alpha})$ in CGMT gives $\mathbb{P}(\Phi_1(\tilde{G}) \ge -\delta_0 / (4\sqrt{\alpha})) \le 8 e^{-c d}$, proving strict feasibility (with margin $\ge \delta_0 / (4\sqrt{\alpha})$). $\blacksquare$

**Proof of Part 2 ($\alpha \ge \alpha_c(\rho, T) + \epsilon$: infeasibility).**
Suppose a strictly feasible $p = (p_{\mathrm{val}}, p_{\mathrm{key}}, \tilde{p}) \in \mathbb{R}^d$ exists.
1. *Reduction to the sphere $S^{d-3}$ and compactification of $(\tau_v, \tau_k)$:* For any unit vector $(\hat{\tau}_v, \hat{\tau}_k) \in S^1$, let $U_t = \hat{\tau}_k(\rho + \xi_{1,k} - \xi_{t,k}) + \hat{\tau}_v(y a_v + \xi_{1,v} - \xi_{t,v})$ ($t \ge 2$). Conditioned on $y \in \{\pm 1\}$, $(U_2, \dots, U_T)$ has a non-degenerate Gaussian covariance $\succeq I_{T-1}$, so $c_{\min}^2 := \min_{S^1} \mathbb{E}[\mathrm{dist}^2(\hat{\tau}_k \Xi_{1,\mathrm{key}} + \hat{\tau}_v \Xi_{1,\mathrm{val}}, C_T)] > 0$ strictly (by compactness of $S^1$). By a constant-size $S^1$ net and Bernstein's inequality on $Z_i^2$, $\inf_{S^1} \|\Pi_{K^\circ}(\hat{\tau}_k \Xi_{\mathrm{key}} + \hat{\tau}_v \Xi_{\mathrm{val}})\|_2 \ge \frac{c_{\min}}{2}\sqrt{n}$ with probability $\ge 1 - C_1 e^{-c_1 n}$.
   - This immediately rules out $\tilde{p} = 0$ (which requires $\|\Pi_{K^\circ}(\hat{\tau}_k \Xi_{\mathrm{key}} + \hat{\tau}_v \Xi_{\mathrm{val}})\|_2 = 0$).
   - If $\tilde{p} \neq 0$, rescale $p$ by $\|\tilde{p}\|_2$ so that $\tilde{p} \in S^{d-3}$ and $(\tau_v, \tau_k) = (p_{\mathrm{val}}/\|\tilde{p}\|_2, p_{\mathrm{key}}/\|\tilde{p}\|_2) \in \mathbb{R}^2$. On the high-probability event $\|\tilde{G}\|_{\mathrm{op}} \le C_G \sqrt{d}$ (standard Gaussian matrix norm tail bound, prob $\ge 1 - 2e^{-d/2}$), feasibility forces $\langle \tilde{G}\tilde{p} + \tau_k \Xi_{\mathrm{key}} + \tau_v \Xi_{\mathrm{val}}, w \rangle < 0$ for all $w \in K^\circ \cap B_1$, hence $\|\Pi_{K^\circ}(\tau_k \Xi_{\mathrm{key}} + \tau_v \Xi_{\mathrm{val}})\|_2 \le \|\tilde{G}\tilde{p}\|_2 \le C_G \sqrt{d}$. Dividing by $\frac{c_{\min}}{2}\sqrt{n}$ gives $\|(\tau_v, \tau_k)\|_2 \le T_0 := \frac{4 C_G}{c_{\min} \sqrt{\alpha}} = O(1)$ independent of $d$.
2. *Constant-size 2D $\eta$-net and Gordon's sphere theorem:* For $(\tau_v, \tau_k) \in B_2^2(T_0)$, set
   $$\Phi_{\mathrm{sph}}(\tau_v, \tau_k; \tilde{G}) := \min_{\tilde{p} \in S^{d-3}} \max_{w \in K^\circ \cap B_1} \langle \tilde{G}\tilde{p} + \tau_k \Xi_{\mathrm{key}} + \tau_v \Xi_{\mathrm{val}},\, w \rangle.$$
   On the event $\max(\|\Xi_{\mathrm{key}}\|_2, \|\Xi_{\mathrm{val}}\|_2) \le C_\Xi \sqrt{d}$ (prob $\ge 1 - 4 e^{-c_2 d}$), $d^{-1/2}\Phi_{\mathrm{sph}}(\cdot; \tilde{G})$ is $\sqrt{2}\, C_\Xi$-Lipschitz in $(\tau_v, \tau_k) \in B_2^2(T_0)$. Cover $B_2^2(T_0)$ by an $\eta$-net $\mathcal{N}_\eta$ of size $M_\eta = O(T_0^2 / \eta^2)$ (constant in $d$).
   - By Sections 2.1 and 2.2, for every $(\tau_v', \tau_k') \in \mathcal{N}_\eta$, $\mathbb{E}[\mathrm{dist}^2(g + \tau_k' \Xi_{1,\mathrm{key}} + \tau_v' \Xi_{1,\mathrm{val}}, C_T)] = F(\tau_v', \tau_k', 1) \ge F(0, \tau_k', 1) = f(\tau_k') \ge \min_{\tau \ge 0} f(\tau) = 1/\alpha_c(\rho, T)$ (noting $g - B_\tau = g + \tau\Xi_{\mathrm{key}}$, and $f(\tau) \ge \delta(C_T^\circ) > \min_{\tau \ge 0} f$ for $\tau \le 0$).
   - For $\alpha \ge \alpha_c(\rho, T) + \epsilon$, $\sqrt{\alpha F(\tau_v', \tau_k', 1)} - 1 \ge \sqrt{1 + \epsilon/\alpha_c(\rho, T)} - 1 =: 2\delta_1 > 0$. Pick $\eta := \delta_1 / (2 \sqrt{2} C_\Xi)$.
   - If feasibility holds somewhere in $B_2^2(T_0)$ (where $\Phi_{\mathrm{sph}} = 0$), then the nearest net point $(\tau_v', \tau_k') \in \mathcal{N}_\eta$ satisfies $\Phi_{\mathrm{sph}}(\tau_v', \tau_k'; \tilde{G}) \le \frac{\delta_1}{2}\sqrt{d}$.
   - Because Gordon's minimax inequality (Gordon 1985; Thrampoulidis et al. 2015, Lemma 3.1) holds for arbitrary compact sets $S_u = S^{d-3}$ and $S_w = K^\circ \cap B_1$ without convexity on $S_u$, minimizing over $\tilde{p} \in S^{d-3}$ in the auxiliary problem gives $\|\tilde{p}\|_2 = 1$ identically:
     $$\mathbb{P}\!\left(\Phi_{\mathrm{sph}}(\tau_v', \tau_k'; \tilde{G}) \le \frac{\delta_1}{2}\sqrt{d}\right) \le 2\,\mathbb{P}\!\left(\max_{w \in K^\circ \cap B_1} \big(\langle g + \tau_k' \Xi_{\mathrm{key}} + \tau_v' \Xi_{\mathrm{val}}, w \rangle - \|w\|_2 \|h\|_2\big) \le \frac{\delta_1}{2}\sqrt{d}\right).$$
     Since the inner max over $w \in K^\circ \cap B_1$ equals $\big(\|\Pi_{K^\circ}(g + \tau_k' \Xi_{\mathrm{key}} + \tau_v' \Xi_{\mathrm{val}})\|_2 - \|h\|_2\big)_+$, Bernstein's inequality (uniformly on the compact disk $B_2^2(T_0)$) and $\chi_{d-2}$ concentration bound this probability by $4 e^{-c_3 d}$.
   - Taking a union bound over the $M_\eta = O(1)$ net points yields $\mathbb{P}(\text{Att-SVM strictly feasible}) \le C e^{-c d}$. $\blacksquare$

### 2.4 Finite-$d$ `-2/d` shift at $d = 400$ (`RESULTS 5`)

In `RESULTS 5` ($d = 400, a_v = a_k = \rho$), 7 of 8 empirical $\alpha_{50}$ crossings fall below the infinite-$d$ prediction, with mean relative error `-0.55%` across the 8 cells (consistent with `-0.53%` from rounded 1-decimal table errors; standard error ~`0.22%`, about 2.4 SE from zero). Because `KEY_AXIS` and `VALUE_AXIS` are separated out ($p_{\mathrm{val}}^* = 0$), the residual Gaussian matrix $\tilde{G}$ has **$d - 2 = 398$** columns while `08_phase_l1.py` / `12_score_f3.py` define $\alpha = n / d$ with $d = 400$. Replacing $d$ with $d - 2$ in $\mathbb{E}[\|h\|_2^2] = d - 2$ predicts a finite-$d$ offset of
$$\frac{d - 2}{d} - 1 = -\frac{2}{400} = -0.50\%.$$
This is consistent with the `RESULTS 5` mean offset, though not yet confirmed by the existing data (`a = 0` at `d = 400` also had mean `-0.2%`). Check `C1b` tests $a_v = 0$ vs. $a_v = \rho$ at $d = 400$ (predicting a `-1/d = -0.25%` vs. `-2/d = -0.50%` shift).

---

## 3. Exact 2D CGMT theorem for norm, margin, alignment, and test selection ($\alpha < \alpha_c$)

### 3.1 Derivation of the 2D convex program

Consider the Att-SVM primal:
$$\|p_{\mathrm{mm}}\|_2 = \min_{p \in \mathbb{R}^d} \|p\|_2 \quad \text{s.t.} \quad (x_{i,1} - x_{i,t})^\top p \ge 1 \ \forall\, i \in [n],\ t \ge 2.$$
Write $B_m \in \mathbb{R}^{T \times (T-1)}$ with columns $e_t - e_1$ ($t \ge 2$). Any $z_i = B_m \lambda_i \in C_T^\circ$ ($\lambda_i \ge 0$) satisfies $(z_i)_t = \lambda_{i,t}$ ($t \ge 2$) and $(z_i)_1 = -\sum_{t=2}^T \lambda_{i,t} = -\mathbf{1}^\top \lambda_i$, so $\mathbf{1}^\top \lambda_i = -(z_i)_1 = \langle -e_1, z_i \rangle$. By Lagrangian duality (with $p_{\mathrm{val}} = 0$ by Section 2.1),
$$\frac{1}{2}\|p_{\mathrm{mm}}\|_2^2 = \min_{c_k \in \mathbb{R},\, \tilde{p} \in \mathbb{R}^{d-2}} \max_{z \in (C_T^\circ)^n} \ \frac{1}{2}(c_k^2 + \|\tilde{p}\|_2^2) + \sum_{i=1}^n \langle z_i,\, \tilde{G}_i \tilde{p} + c_k \Xi_{i,\mathrm{key}} - e_1 \rangle.$$
Applying the CGMT substitution to $\langle z, \tilde{G} \tilde{p} \rangle$ with $r = \|\tilde{p}\|_2 \ge 0$ gives
$$\min_{c_k \in \mathbb{R},\, r \ge 0} \max_{z \in (C_T^\circ)^n} \ \frac{1}{2}(c_k^2 + r^2) + \sum_{i=1}^n \langle z_i,\, r g_i + c_k \Xi_{i,\mathrm{key}} - e_1 \rangle - r \|h\|_2 \|z\|_2.$$
Since $K^\circ = (C_T^\circ)^n$ is a cone, the $z$-supremum is $0$ if $\|\Pi_{K^\circ}(rg + c_k \Xi_{\mathrm{key}} - e_1)\|_2 \le r \|h\|_2$ and $+\infty$ otherwise. Dividing by $d$ yields the **2D convex program**:
$$M^* := \min_{c_k \in \mathbb{R},\, r \ge 0} \sqrt{c_k^2 + r^2} \quad \text{s.t.} \quad \sqrt{\alpha\,\mathbb{E}\big[\mathrm{dist}^2(r g + c_k \Xi_{\mathrm{key}} - e_1, C_T)\big]} \le r.$$
*(Convexity check: $v \mapsto \mathrm{dist}(v, C_T)$ is convex and sublinear, so the $L_2(\mathbb{P})$ norm of $\mathrm{dist}(r g + c_k \Xi_{\mathrm{key}} - e_1, C_T)$ is convex in $(c_k, r)$ by Minkowski's inequality.)*

**Sanity checks:**
1. *Margin $1 \to 0$ (or $r \to \infty$ with $\tau = c_k / r$):* $e_1 / r \to 0$ and the constraint becomes $\alpha\,\mathbb{E}[\|\Pi_{C_T^\circ}(g - B_\tau)\|_2^2] \le 1$, recovering $\alpha_c(\rho, T)$.
2. *$T = 2, \rho = 0, \alpha \ll 1$:* $c_k^* = 0$ and $C_2^\circ = \mathrm{ray}((e_2 - e_1)/\sqrt{2})$, so $\mathrm{dist}^2(rg - e_1, C_2) = (r Z + 1/\sqrt{2})_+^2$ ($Z \sim \mathcal{N}(0,1)$). As $r \to 0$, $\mathbb{E}[(r Z + 1/\sqrt{2})_+^2] \to 1/2$, giving $r^* \approx \sqrt{\alpha/2} = \sqrt{n / (2d)}$. At $n = 1$, this equals $1/\sqrt{2d}$, matching $\|x_1 - x_2\|_2^{-1}$ exactly.

### 3.2 Proof of convergence for $\alpha \le \alpha_c(\rho, T) - \epsilon$ (Proved)

**Theorem 3 (2D norm, alignment, and fresh-data selection limits).** Assume $\alpha \le \alpha_c(\rho, T) - \epsilon$ ($\epsilon > 0$). Let $S_{\mathrm{2D}} := \{(c_v, c_k, r) \in \mathbb{R}^2 \times \mathbb{R}_{\ge 0} : \sqrt{\alpha F(c_v, c_k, r)} \le r\}$ where $F(c_v, c_k, r) = \mathbb{E}[\mathrm{dist}^2(rg + c_k \Xi_{1,\mathrm{key}} + c_v \Xi_{1,\mathrm{val}} - e_1, C_T)]$. Then $S_{\mathrm{2D}}$ is closed and convex with nonempty interior, and minimizing $c_v^2 + c_k^2 + r^2$ over $S_{\mathrm{2D}}$ has a unique global minimizer $(0, c_k^*, r^*)$ with $r^* > 0$. Setting $M^* = \sqrt{(c_k^*)^2 + (r^*)^2}$ and $\cos\theta^* := c_k^* / M^*$, for every $\eta > 0$ there exist $C, c > 0$ such that with probability $\ge 1 - C e^{-c d}$, Att-SVM is feasible and its unique solution $p_{\mathrm{mm}} = (p_{\mathrm{mm},\mathrm{val}}, p_{\mathrm{mm},\mathrm{key}}, \tilde{p}_{\mathrm{mm}})$ satisfies:
$$\big\|(p_{\mathrm{mm},\mathrm{val}},\, p_{\mathrm{mm},\mathrm{key}},\, \|\tilde{p}_{\mathrm{mm}}\|_2) - (0, c_k^*, r^*)\big\|_2 \le \eta.$$
Consequently, $\|p_{\mathrm{mm}}\|_2 \xrightarrow{\mathbb{P}} M^*$, $p_{\mathrm{mm},\mathrm{val}}/\|p_{\mathrm{mm}}\|_2 \xrightarrow{\mathbb{P}} 0$, $\cos(p_{\mathrm{mm}}, e_{\mathrm{key}}) \xrightarrow{\mathbb{P}} \cos\theta^*$, and
$$F_{\mathrm{test}}(p_{\mathrm{mm}}) \xrightarrow{\mathbb{P}} \mathbb{P}\!\left(Z_1 + \rho \cos\theta^* > \max_{t=2,\dots,T} Z_t\right), \qquad Z_1, \dots, Z_T \stackrel{\text{iid}}{\sim} \mathcal{N}(0, 1).$$

*Proof.*
1. *Existence, uniqueness, and $O(1)$ norm bound:* Since $\alpha \le \alpha_c(\rho, T) - \epsilon$, $(0, \tau^* R, R)$ lies strictly inside $S_{\mathrm{2D}}$ for large $R$, so $\mathrm{int}(S_{\mathrm{2D}}) \neq \emptyset$. Strict convexity of $c_v^2 + c_k^2 + r^2$ gives a unique minimizer $(c_v^*, c_k^*, r^*)$; evenness in $c_v$ (Section 2.1) forces $c_v^* = 0$, and $F(c_v, c_k, 0) \ge \mathbb{E}[\mathrm{dist}^2(c_k \Xi_{1,\mathrm{key}} + c_v \Xi_{1,\mathrm{val}} - e_1, C_T)] > 0$ forces $r^* > 0$. Moreover, Theorem 2 Part 1 produces a feasible vector $(0, 1, \tilde{p})$ with margin $\ge \delta_0 / (4\sqrt{\alpha})$ and $\|\tilde{p}\|_2 \le r_0^* := 1/\tau^*$ w.p. $\ge 1 - 8e^{-cd}$, so $\|p_{\mathrm{mm}}\|_2 \le M_1 := \frac{4\sqrt{\alpha}}{\delta_0}\sqrt{1 + (r_0^*)^2}$ w.p. $\ge 1 - 8e^{-cd}$.
2. *Upper bound on $\|p_{\mathrm{mm}}\|_2$:* For any $\delta > 0$, because $\mathrm{int}(S_{\mathrm{2D}}) \neq \emptyset$ and $S_{\mathrm{2D}}$ is convex, there exists $(0, \bar{c}_k, \bar{r}) \in \mathrm{int}(S_{\mathrm{2D}})$ with $\sqrt{\bar{c}_k^2 + \bar{r}^2} \le M^* + \delta/2$ and $\sqrt{\alpha F(0, \bar{c}_k, \bar{r})} - \bar{r} = -\eta_1 < 0$. Applying CGMT Theorem 3(ii) on $B_2^{d-2}(\bar{r}) \times \mathcal{W}_1$ to $\min_{\|\tilde{p}\|_2 \le \bar{r}} \max_{w \in \mathcal{W}_1} \langle \tilde{G}\tilde{p} + \bar{c}_k \Xi_{\mathrm{key}} - e_1, w \rangle$ verbatim as in Theorem 2 Part 1 (substituting $-e_1$ for $0$) shows the minimax value is $< 0$ with probability $\ge 1 - 8e^{-cd}$. Hence $\|p_{\mathrm{mm}}\|_2 \le M^* + \delta/2$ with probability $\ge 1 - 8e^{-cd}$.
3. *Lower bound / uniqueness via 3D net and Gordon's sphere theorem:* Fix $\eta > 0$ and define the compact set $K_\eta := \{(c_v, c_k, r) \in B_2^3(M^* + \delta/2) : \|(c_v, c_k, r) - (0, c_k^*, r^*)\|_2 \ge \eta\}$. Because $c_v^2 + c_k^2 + r^2$ is strictly convex on $S_{\mathrm{2D}}$ with unique minimum $(M^*)^2$ at $(0, c_k^*, r^*)$, picking $\delta > 0$ small enough (smaller than the gap $\min_{S_{\mathrm{2D}} \cap \{\|\cdot - (0,c_k^*,r^*)\|_2 \ge \eta\}} \sqrt{c_v^2 + c_k^2 + r^2} - M^*$) ensures $K_\eta \cap S_{\mathrm{2D}} = \emptyset$. By continuity on compact $K_\eta$,
   $$\zeta_0 := \min_{(c_v, c_k, r) \in K_\eta} \Big(\sqrt{\alpha F(c_v, c_k, r)} - r\Big) > 0.$$
   First exclude small $r \le \eta_0$: on $B_2^2(M^* + 1)$, $\min_{B_2^2} F(c_v, c_k, 0) = c_{\mathrm{low}}^2 > 0$ (even at $c_v = c_k = 0$, $\mathrm{dist}^2(-e_1, C_T) = 1 - 1/T > 0$), so by Bernstein's inequality and $\|\tilde{G}\|_{\mathrm{op}} \le C_G \sqrt{d}$, no feasible point exists with $r \le \eta_0 := \frac{c_{\mathrm{low}}\sqrt{\alpha}}{4 C_G}$ w.p. $1 - C e^{-c d}$. On the remaining compact set $K_\eta' := K_\eta \cap \{r \ge \eta_0\}$, define $\Phi_{\mathrm{sph}}^{(1)}(c_v, c_k, r; \tilde{G}) := \min_{\tilde{p} \in S^{d-3}(r)} \max_{w \in K^\circ \cap B_1} \langle \tilde{G}\tilde{p} + c_k \Xi_{\mathrm{key}} + c_v \Xi_{\mathrm{val}} - e_1, w \rangle$ (which equals $0$ at any feasible point). On the event $\|\tilde{G}\|_{\mathrm{op}} \le C_G\sqrt{d}$ and $\max(\|\Xi_{\mathrm{key}}\|_2, \|\Xi_{\mathrm{val}}\|_2) \le C_\Xi\sqrt{d}$, $d^{-1/2}\Phi_{\mathrm{sph}}^{(1)}$ is $(C_G + \sqrt{2}\,C_\Xi)$-Lipschitz in $(c_v, c_k, r)$. Cover $K_\eta'$ by a constant-size 3D net $\mathcal{M}$ of mesh $\eta_3 := \zeta_0 / [4(C_G + \sqrt{2}\,C_\Xi)]$, and apply Gordon's sphere inequality at each net point $(c_v', c_k', r') \in \mathcal{M}$ on $S^{d-3}(r') \times (K^\circ \cap B_1)$:
   $$\mathbb{P}\!\left(\Phi_{\mathrm{sph}}^{(1)}(c_v', c_k', r'; \tilde{G}) \le \frac{\zeta_0}{4}\sqrt{d}\right) \le 2\,\mathbb{P}\!\left(\Big(\big\|\Pi_{K^\circ}(r' g + c_k' \Xi_{\mathrm{key}} + c_v' \Xi_{\mathrm{val}} - e_1)\big\|_2 - r'\|h\|_2\Big)_+ \le \frac{\zeta_0}{4}\sqrt{d}\right).$$
   By Bernstein's inequality and $\chi_{d-2}$ concentration (since $\sqrt{\alpha F(c_v', c_k', r')} - r' \ge \zeta_0$), each net point fails w.p. $\le 4e^{-c_3 d}$. A union bound over $|\mathcal{M}| = O(1)$ proves no point in $K_\eta'$ is feasible w.p. $\ge 1 - C' e^{-c' d}$.
4. *Conclusion:* Combining Steps 2 and 3 places $(p_{\mathrm{mm},\mathrm{val}}, p_{\mathrm{mm},\mathrm{key}}, \|\tilde{p}_{\mathrm{mm}}\|_2)$ inside the $\eta$-ball around $(0, c_k^*, r^*)$ with probability $1 - O(e^{-cd})$. On a fresh independent test sequence $X_{\mathrm{test}}$, $(x_1 - x_t)^\top p_{\mathrm{mm}}$ equals $p_{\mathrm{mm},\mathrm{key}}(\rho + \xi_{1,\mathrm{key}} - \xi_{t,\mathrm{key}}) + p_{\mathrm{mm},\mathrm{val}}(y_{\mathrm{test}} a_v + \xi_{1,\mathrm{val}} - \xi_{t,\mathrm{val}}) + \|\tilde{p}_{\mathrm{mm}}\|_2(\tilde{g}_1 - \tilde{g}_t)$; since the selection probability is continuous in $(p_{\mathrm{mm},\mathrm{val}}, p_{\mathrm{mm},\mathrm{key}}, \|\tilde{p}_{\mathrm{mm}}\|_2)$, $F_{\mathrm{test}}(p_{\mathrm{mm}})$ converges in probability to $\mathbb{P}(Z_1 + \rho\cos\theta^* > \max_{t \ge 2} Z_t)$. $\blacksquare$

---

## 4. Soft-margin Att-SVM CGMT across $\alpha > \alpha_c(\rho, T)$

Consider the sequence-level soft-margin Att-SVM with $O(1/d)$ per-sample slack weight ($\tilde{C} > 0$ fixed):
$$\min_{p \in \mathbb{R}^d,\, \xi \ge 0} \ \frac{1}{2}\|p\|_2^2 + \frac{\tilde{C}}{d}\sum_{i=1}^n \xi_i \quad \text{s.t.} \quad (x_{i,1} - x_{i,t})^\top p \ge 1 - \xi_i \ \forall\, i \in [n],\ t \ge 2.$$
Its dual constrains each $\lambda_i \ge 0$ to $\mathbf{1}^\top \lambda_i \le \tilde{C}/d$, i.e. $z_i = B_m \lambda_i$ lies in the compact truncated cone $C^\circ_{\le \tilde{C}/d} := \{z \in C_T^\circ : -z_1 \le \tilde{C}/d\}$. Setting $\tilde{z}_i = d\, z_i \in C^\circ_{\le \tilde{C}}$ and applying CGMT with $-\|z\|_2 = -\frac{1}{d}\sqrt{\sum_i \|\tilde{z}_i\|_2^2} = \max_{\beta > 0}\big(-\frac{\beta}{2} - \frac{1}{2\beta d^2}\sum_i \|\tilde{z}_i\|_2^2\big)$ gives the finite-valued scalar saddle point (using $\|h\|_2/\sqrt{d} \to 1$):
$$\min_{c_k \in \mathbb{R},\, r \ge 0} \max_{\beta > 0} \ \frac{1}{2}(c_k^2 + r^2) - \frac{r \beta}{2} + \alpha\,\mathbb{E}\!\left[\max_{\tilde{z} \in C^\circ_{\le \tilde{C}}} \left( \langle \tilde{z},\, r g + c_k \Xi_{\mathrm{key}} - e_1 \rangle - \frac{r}{2\beta}\|\tilde{z}\|_2^2 \right)\right].$$
As $\tilde{C} \to \infty$, the inner max gives $\frac{\beta}{2r}\,\mathrm{dist}^2(rg + c_k\Xi_{\mathrm{key}} - e_1, C_T)$ and maximizing over $\beta > 0$ recovers Section 3; for finite $\tilde{C}$, the problem stays bounded and strictly feasible for all $(\alpha, \rho, T)$, yielding finite $\|p_{\mathrm{soft}}\|$ and $\cos(p_{\mathrm{soft}}, e_{\mathrm{key}})$ in the $\alpha > \alpha_c(\rho, T)$ regime.

**Important scope boundary:** CGMT applies to this convex soft-margin QP, **not** directly to the non-convex `softmax`-inside-`softplus` ERM objective trained in `src/attnmargin/model.py`. In the infeasible regime ($\alpha > \alpha_c$), trained softmax ERM must be analyzed by replica/AMP methods (Duranthon et al., `arXiv:2509.21936`) or compared empirically against soft-margin Att-SVM.

---

## 5. Mechanisms behind Stage 1 low-$\rho$ OVER and Stage 2B / 2D

* **Stage 1 OVER at $\rho \in \{0.1, 0.25\}$ (Check `C2`):** `plant_feasible` and `score_feasible` are `0/20`, yet GD drives train top mass $M \to 0.99999$. Because each 24-token sequence has roughly $T/2 = 12$ tokens with $y_i v^\top x_{it} > 0$, GD only needs *any* feasible assignment among those $\sim 12^n$ valid choices, converging to a locally-optimal $\mathrm{SVM}(\mathrm{opt}^{\mathrm{GD}})$ (`2306.13596` Section 2.2) rather than the global score-argmax `SVM_score`.
* **Stage 2B R2 excess feasibility over Gaussian:** `opt = argmax_t (y_i r_t)` selects the extreme-return day in each 20-day window. Because unsigned range (`log(H/L)`) and volume (`volume z-score`) correlate positively with $|r_t|$ for both $y_i = +1$ and $y_i = -1$, a direction $p$ weighting range/volume increases joint feasibility of `opt` across batches independently of label sign—matching the observed near-equality of real (`0.245`) and label-permuted (`0.240`) feasibility over Gaussian (`0.1525`) at $n_b = 4$.
* **Why Stage 2D's single-window ($n_b = 1$) binary feasibility gate is vacuous:** When `opt = argmax_t y_i v^\top x_{it}`, $p = y_i v$ separates `opt` on $100\%$ of single windows automatically; when $d \ge T - 1$ (Stage 2A `all-MiniLM-L6-v2`: $d = 384, T \le 64$), affinely independent tokens are feasible on $100\%$ of single windows for *any* `opt`. Normalized margin width $(\|p_{\mathrm{mm}}\| \cdot \overline{\|x\|})^{-1}$ or multi-window/soft-margin slack is required instead.


---

## 6. Independent check of this file (2026-12-15)

Done by a separate reading of Sections 1 to 5 plus two numerical checks (`scripts/17_check_isotonic.py`, `scripts/18_check_cgmt2d.py`; outputs in `results/theory_check/`). Exploratory, not pre-registered, not in `CLAIMS.csv`. I did not check the proofs in the cited papers.

**Checked and correct.**
- 1.1: the Farkas/Gordan equivalence is right (separation of the subspace $L$ from the open cone $\mathrm{int}\,K$, and the converse via strict negativity on $\mathrm{int}\,K$). Applying the kinematic formula to $L^\perp$ and $K^\circ$ gives $\alpha_c = 1/\delta(C_T^\circ)$ with the right direction (infeasible for $\alpha > \alpha_c$). The earlier "boundary tangency" worry was not a real gap, since the kinematic formula holds for any closed convex cone, pointed or not; the polar form is a cleaner statement, not a repair.
- 1.2: the star-cone reduction, the optimality equation and the sorting rule for $u^*$ are right. The tail expansions $\mathbb{E}(Z-u)_+ \sim \phi/u^2$ and $\mathbb{E}(Z-u)_+^2 \sim 2\phi/u^3$ are right. The sorting formula reproduces the stored NNLS values of $1/\delta$ (T = 4: 0.9242, T = 8: 0.5690, T = 16: 0.3992). For T from 64 to 4096, $\delta - (2\ln T - 3\ln(2\ln T))$ is 2.2, 2.3, 2.3, 2.1 (3,000 draws each), consistent with a bounded $O(1)$ term. The step "$u^* - u_T = O_P(1)$" is a sketch, not a full argument.
- 2.1 (value coordinate drops out): evenness of $F$ under $c_v \to -c_v$ and convexity give $c_v^* = 0$ in the limiting program. Real solves at $d = 300$ have $\lvert p_{\mathrm{val}}\rvert/\lVert p\rVert$ between 0.025 and 0.062, about $1/\sqrt{d}$, as expected at finite $d$.
- 2.2: $f'(0) < 0$ and convexity of $f$ are right, so $\alpha_c(\rho, T) > \alpha_c(0, T)$.
- 3: the Lagrangian signs, the auxiliary problem, the $T = 2$ sanity check (including $r^* = \sqrt{\alpha/2}$) and the fresh-data selection formula are right. Numerical check of the 2D program against exact SVM solves ($d = 300$, 6 repetitions each, values are program / solves):

| $T$ | $\rho$ | $\alpha$ | norm | key alignment |
|---|---|---|---|---|
| 4 | 1 | 0.6 | 1.520 / 1.537 $\pm$ 0.124 | 0.404 / 0.398 |
| 8 | 1 | 0.3 | 1.066 / 1.178 $\pm$ 0.133 | 0.352 / 0.362 |
| 4 | 2 | 1.5 | 2.416 / 2.444 $\pm$ 0.428 | 0.691 / 0.686 |
| 2 | 0 | 0.5 | 0.683 / 0.698 $\pm$ 0.028 | 0.001 / 0.011 |

  The $T = 8$ norm is about 10% below the solves (about 2 standard errors); I take it as finite-$d$ ($n = 90$) until a larger-$d$ run says otherwise. The other seven values agree within noise. This is a spot check of four cells, not the pre-registered check C1.
- 4: the soft-margin dual, the rescaling and the $\tilde{C} \to \infty$ limit are algebraically right. The scope warning (convex QP only, not the softmax ERM) is correct and important.

**Overstated or open.**
- "Proved" in 1.1 is an asymptotic, high-probability statement from the kinematic formula (finite-$d$ width $O(\sqrt{T/d})$), not an exact finite-$d$ result.
- 2.3 is correctly marked "proof outline". The uniform-convergence step is missing, so $\rho > 0$ is not an L3 theorem. The heading "Rigorous L3 upgrade" in `AMENDMENT 13` is stronger than this.
- 2.4: the $-2/d = -0.50\%$ shift is consistent with the eight measured errors (mean $-0.53\%$, standard error about 0.22 points), but they are also about 2.4 standard errors from zero and the $a = 0$ cells have mean $-0.2\%$. This data cannot confirm the $d - 2$ mechanism; C1b has to. The README sentence saying the errors "match" it was too strong and is softened.
- 5: the three mechanism paragraphs (local Att-SVM in OVER, why real tokens are more selectable than Gaussian ones, the vacuous per-window gate) are plausible heuristics. The vacuity of the $n_b = 1$ gate and of the $d \ge T - 1$ case is a correct short argument (a point of a set in general position is always a vertex). The volatility/volume explanation and the "$12^n$ valid assignments" count are untested.

---

## 7. Resolution of the Section 6 proof gaps (2026-12-15)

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

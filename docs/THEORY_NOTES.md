# Theory notes: derivations, proof status, and extensions

Full derivations accompanying `HYPOTHESES.md` (`AMENDMENT 9`, `AMENDMENT 11`, `AMENDMENT 13`, `AMENDMENT 13a`).
Status labels are explicit throughout: **Proved** (complete argument under stated assumptions), **Proof outline** (reduces to a standard named technical step noted explicitly), or **Heuristic / Roadmap**.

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
* **Kinematic threshold (Proved under standard ALMT conditions).**
  - If $d \ge nT$, $L = \mathbb{R}^{nT}$ almost surely, so $L \cap \mathrm{int}(K) \neq \emptyset$ with probability 1 (note $\alpha = n/d \le 1/T < 1/\delta(C_T^\circ)$ since $\delta(C_T^\circ) < T - 1$).
  - If $d < nT$, left-orthogonal invariance of the Gaussian matrix $G$ implies $L^\perp$ is distributed uniformly on the Grassmannian of $(nT - d)$-dimensional subspaces of $\mathbb{R}^{nT}$. By the approximate kinematic formula of Amelunxen, Lotz, McCoy, and Tropp (2014, Theorem I) and additivity of statistical dimension over Cartesian products ($\delta(K^\circ) = n\,\delta(C_T^\circ)$), the intersection transition occurs at
    $$\dim(L^\perp) + \delta(K^\circ) = nT \iff (nT - d) + n\,\delta(C_T^\circ) = nT \iff \alpha_c(T) := \frac{n}{d} = \frac{1}{\delta(C_T^\circ)},$$
    with transition width $O(\sqrt{nT})/d = O(\sqrt{T/d})$ in $\alpha$.

### 1.2 Star-cone isotonic projection and large-$T$ scaling of $\delta(C_T^\circ)$

By Moreau's decomposition ($g = \Pi_{C_T}(g) + \Pi_{C_T^\circ}(g)$ orthogonally), for $g \sim \mathcal{N}(0, I_T)$:
$$\delta(C_T^\circ) = \mathbb{E}\big[\|\Pi_{C_T^\circ}(g)\|_2^2\big] = \mathbb{E}\big[\mathrm{dist}^2(g, C_T)\big].$$
Fixing $s_1 = u \in \mathbb{R}$, the optimal choice of $s_t \le u$ ($t \ge 2$) in $\min_{s \in C_T} \|g - s\|_2^2$ is $s_t = \min(u, g_t)$, giving
$$\mathrm{dist}^2(g, C_T) = \min_{u \in \mathbb{R}} \left[ (u - g_1)^2 + \sum_{t=2}^T (g_t - u)_+^2 \right], \qquad (x)_+ := \max(0, x).$$
This is isotonic regression on a $T$-node star graph (root $1$ above $T - 1$ leaves). Differentiating in $u$ gives the unique optimality equation
$$u^* - g_1 = \sum_{t=2}^T (g_t - u^*)_+.$$
Sorting $g_{(1)} \ge g_{(2)} \ge \dots \ge g_{(T-1)}$ from $\{g_2, \dots, g_T\}$ gives $u^* = g_1$ (and distance $0$) if $g_1 \ge g_{(1)}$, and otherwise $u^* = \bar{g}_k := (g_1 + \sum_{j=1}^k g_{(j)})/(k + 1)$ for the unique $k$ with $g_{(k)} > \bar{g}_k \ge g_{(k+1)}$ ($O(T \log T)$ exact evaluation per draw without `nnls`).

**Asymptotic scaling as $T \to \infty$:** Let $\bar{\Phi}(u) = \mathbb{P}(Z > u)$ and $\phi(u)$ be the standard normal tail and density. For $u \to \infty$, integration by parts gives
$$\mathbb{E}[(Z - u)_+] = \phi(u) - u \bar{\Phi}(u) \sim \frac{\phi(u)}{u^2}, \qquad \mathbb{E}[(Z - u)_+^2] = (1 + u^2)\bar{\Phi}(u) - u\phi(u) \sim \frac{2\phi(u)}{u^3}.$$
Balancing $(T - 1)\mathbb{E}[(Z - u)_+] = u$ yields $T \phi(u_T) \sim u_T^3$, so
$$\frac{u_T^2}{2} = \ln T - \frac{3}{2}\ln(2\ln T) + O(1) \implies u_T^2 = 2\ln T - 3\ln(2\ln T) + O(1).$$
At $u = u_T$, the empirical sum $\sum_{t=2}^T (g_t - u_T)_+$ has variance bounded by $(T - 1)\mathbb{E}[(Z - u_T)_+^2] \sim 2 u_T^3 / u_T^3 = O(1)$, so $u^* - u_T = O_{\mathbb{P}}(1)$ while $u_T \sim \sqrt{2\ln T}$. Hence
$$\delta(C_T^\circ) = 2\ln T - 3\ln(2\ln T) + O(1), \qquad \alpha_c(T) = \frac{1}{\delta(C_T^\circ)} \sim \frac{1}{2\ln T}.$$
The large negative $-3\ln(2\ln T)$ term explains why at realistic sequence lengths $T \in [2, 16]$, $\delta(C_T^\circ)$ rises slowly from $0.500$ ($T=2$) to $2.507$ ($T=16$) rather than linearly in $T$.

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

### 2.3 Compactification and CGMT reduction for $p_{\mathrm{key}} > 0$ (Proof outline)

Whenever $p_{\mathrm{key}} > 0$, positive scale invariance reduces feasibility to $p_{\mathrm{key}} = 1$ and $\inf_{\tilde{p} \in \mathbb{R}^{d-2}} \max_{w \in K^\circ \cap B_1} \langle \tilde{G}\tilde{p} + \Xi_{\mathrm{key}}, w \rangle < 0$.
* For $\alpha > \alpha_c(\rho, T) > \alpha_c(0, T)$, the zero-signal sphere problem satisfies $\min_{\|\hat{p}\|_2 = 1} \max_{w \in K^\circ \cap B_1} \langle \tilde{G}\hat{p}, w \rangle \ge c_0 \sqrt{d}$ with probability $1 - e^{-cd}$ (by Gordon's theorem / ALMT), while $\|\Xi_{\mathrm{key}}\|_2 \le C_\Xi \sqrt{d}$ w.h.p.
* Thus for every $\tilde{p}$ with $\|\tilde{p}\|_2 > R_0 := 2 C_\Xi / c_0$,
  $$\max_{w \in K^\circ \cap B_1} \langle \tilde{G}\tilde{p} + \Xi_{\mathrm{key}}, w \rangle \ge \|\tilde{p}\|_2 c_0 \sqrt{d} - \|\Xi_{\mathrm{key}}\|_2 \ge C_\Xi \sqrt{d} > 0.$$
  This Candès–Sur compactification restricts the unbounded search over $\tilde{p} \in \mathbb{R}^{d-2}$ to the **compact convex ball** $B_2^{d-2}(R_0)$.
* Applying CGMT (Thrampoulidis, Oymak, Hassibi 2015, Theorem 3) to the bilinear convex-concave minimax on $B_2^{d-2}(R_0) \times (K^\circ \cap B_2^{nT}(1))$ yields the auxiliary problem
  $$\phi_{R_0}(g, h) = \min_{0 \le r \le R_0} \big( \|\Pi_{K^\circ}(r g + \Xi_{\mathrm{key}})\|_2 - r \|h\|_2 \big), \qquad g \sim \mathcal{N}(0, I_{nT}),\ h \sim \mathcal{N}(0, I_{d-2}).$$
  Dividing by $r \sqrt{d}$ and writing $\tau = 1/r$ gives $\frac{1}{\sqrt{d}}\phi_{R_0} < 0 \iff \alpha f(\tau) < 1$ in probability, i.e. $\alpha_c(\rho, T) = [\min_{\tau \ge 0} f(\tau)]^{-1}$.
* **Remaining technical step for a complete theorem (L3):** Establishing uniform convergence of the 1D convex random process $r \mapsto \frac{1}{\sqrt{d}}\|\Pi_{K^\circ}(r g + \Xi_{\mathrm{key}})\|_2 - \frac{r}{\sqrt{d}}\|h\|_2$ to its deterministic limit over $r \in [0, R_0]$ (for infeasibility) and over a fixed bounded neighborhood of $1/\tau^*$ (for feasibility).

### 2.4 Finite-$d$ `-2/d` shift at $d = 400$ (`RESULTS 5`)

In `RESULTS 5` ($d = 400, a_v = a_k = \rho$), 7 of 8 empirical $\alpha_{50}$ crossings fall below the infinite-$d$ prediction, with mean relative error `-0.55%` across the 8 cells. Because `KEY_AXIS` and `VALUE_AXIS` are separated out ($p_{\mathrm{val}}^* = 0$), the residual Gaussian matrix $\tilde{G}$ has **$d - 2 = 398$** columns while `08_phase_l1.py` / `12_score_f3.py` define $\alpha = n / d$ with $d = 400$. Replacing $d$ with $d - 2$ in $\mathbb{E}[\|h\|_2^2] = d - 2$ predicts a finite-$d$ offset of
$$\frac{d - 2}{d} - 1 = -\frac{2}{400} = -0.50\%,$$
which accounts quantitatively for the `-0.55%` mean discrepancy (unlike $a = 0$, where no axes are singled out and mean error at $d = 400$ was `-0.20%`). Check `C1b` tests $a_v = 0$ vs. $a_v = \rho$ at $d = 400$ (predicting a `-1/d = -0.25%` vs. `-2/d = -0.50%` shift).

---

## 3. Exact 2D CGMT program for norm, margin, alignment, and test selection ($\alpha < \alpha_c$)

Consider the Att-SVM primal:
$$\|p_{\mathrm{mm}}\|_2 = \min_{p \in \mathbb{R}^d} \|p\|_2 \quad \text{s.t.} \quad (x_{i,1} - x_{i,t})^\top p \ge 1 \ \forall\, i \in [n],\ t \ge 2.$$
Write $B_m \in \mathbb{R}^{T \times (T-1)}$ with columns $e_t - e_1$ ($t \ge 2$). Any $z_i = B_m \lambda_i \in C_T^\circ$ ($\lambda_i \ge 0$) satisfies $(z_i)_t = \lambda_{i,t}$ ($t \ge 2$) and $(z_i)_1 = -\sum_{t=2}^T \lambda_{i,t} = -\mathbf{1}^\top \lambda_i$. Therefore:
$$\mathbf{1}^\top \lambda_i = -(z_i)_1 = \langle -e_1, z_i \rangle.$$
By Lagrangian duality (and $p_{\mathrm{val}} = 0$ by Section 2.1), the squared norm solves
$$\frac{1}{2}\|p_{\mathrm{mm}}\|_2^2 = \min_{c_k \in \mathbb{R},\, \tilde{p} \in \mathbb{R}^{d-2}} \max_{z \in (C_T^\circ)^n} \ \frac{1}{2}(c_k^2 + \|\tilde{p}\|_2^2) + \sum_{i=1}^n \langle z_i,\, \tilde{G}_i \tilde{p} + c_k \Xi_{i,\mathrm{key}} - e_1 \rangle.$$
Applying CGMT to $\langle z, \tilde{G} \tilde{p} \rangle$ with $r = \|\tilde{p}\|_2 \ge 0$ yields the auxiliary problem
$$\min_{c_k \in \mathbb{R},\, r \ge 0} \max_{z \in (C_T^\circ)^n} \ \frac{1}{2}(c_k^2 + r^2) + \sum_{i=1}^n \langle z_i,\, r g_i + c_k \Xi_{i,\mathrm{key}} - e_1 \rangle - r \|h\|_2 \|z\|_2.$$
Because $K^\circ = (C_T^\circ)^n$ is a cone, the $z$-dependent part is positively homogeneous of degree 1 in $z$: its supremum over $z \in K^\circ$ is $0$ if $\|\Pi_{K^\circ}(rg + c_k \Xi_{\mathrm{key}} - e_1)\|_2 \le r \|h\|_2$, and $+\infty$ otherwise. Dividing by $d$ (using $\|h\|_2^2 / d \to 1$ and $n/d \to \alpha$) yields the **2D convex program**:
$$\|p_{\mathrm{mm}}\| \xrightarrow{\mathbb{P}} \min_{c_k \in \mathbb{R},\, r \ge 0} \sqrt{c_k^2 + r^2} \quad \text{s.t.} \quad \sqrt{\alpha\,\mathbb{E}\big[\mathrm{dist}^2(r g + c_k \Xi_{\mathrm{key}} - e_1, C_T)\big]} \le r.$$
*(Convexity check: $v \mapsto \mathrm{dist}(v, C_T)$ is convex and sublinear, so the $L_2(\mathbb{P})$ norm of $\mathrm{dist}(r g + c_k \Xi_{\mathrm{key}} - e_1, C_T)$ is convex in $(c_k, r)$ by Minkowski's inequality.)*

**Sanity checks:**
1. *Margin $1 \to 0$ (or $r \to \infty$ with $\tau = c_k / r$):* $e_1 / r \to 0$ and the constraint becomes $\alpha\,\mathbb{E}[\|\Pi_{C_T^\circ}(g - B_\tau)\|_2^2] \le 1$, recovering $\alpha_c(\rho, T)$.
2. *$T = 2, \rho = 0, \alpha \ll 1$:* $c_k^* = 0$ and $C_2^\circ = \mathrm{ray}((e_2 - e_1)/\sqrt{2})$, so $\mathrm{dist}^2(rg - e_1, C_2) = (r Z + 1/\sqrt{2})_+^2$ ($Z \sim \mathcal{N}(0,1)$). As $r \to 0$, $\mathbb{E}[(r Z + 1/\sqrt{2})_+^2] \to 1/2$, giving $r^* \approx \sqrt{\alpha/2} = \sqrt{n / (2d)}$. At $n = 1$, this equals $1/\sqrt{2d}$, matching $\|x_1 - x_2\|_2^{-1}$ exactly.

**Zero-parameter predictions from $(c_k^*, r^*)$:**
* Norm and margin: $\|p_{\mathrm{mm}}\| = \sqrt{(c_k^*)^2 + (r^*)^2}$, $\gamma_{\mathrm{mm}} = 1 / \|p_{\mathrm{mm}}\|$.
* Key alignment: $\cos(p_{\mathrm{mm}}, e_{\mathrm{key}}) = c_k^* / \|p_{\mathrm{mm}}\|$.
* Fresh-data selection of $p_{\mathrm{mm}}$: since $(x_1 - x_t)^\top p_{\mathrm{mm}} = c_k^*(\rho + \xi_{1,\mathrm{key}} - \xi_{t,\mathrm{key}}) + r^*(\tilde{g}_1 - \tilde{g}_t)$, where $(c_k^* \xi_{\cdot,\mathrm{key}} + r^* \tilde{g}_\cdot) \stackrel{\text{iid}}{\sim} \mathcal{N}(0, \|p_{\mathrm{mm}}\|^2)$,
  $$F_{\mathrm{test}}(p_{\mathrm{mm}}) = \mathbb{P}\!\left(Z_1 + \rho \cos(p_{\mathrm{mm}}, e_{\mathrm{key}}) > \max_{t=2,\dots,T} Z_t\right), \qquad Z_1, \dots, Z_T \stackrel{\text{iid}}{\sim} \mathcal{N}(0, 1).$$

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

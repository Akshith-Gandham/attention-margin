"""Scalar CGMT programs for the planted-token Att-SVM (see docs/THEORY_NOTES.md)."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from attnmargin.data import Array

_PHI = np.vectorize(NormalDist().cdf)


def dist2_star(V: Array) -> Array:
    """dist^2(v, C_T) for rows v of V, with the query in column 0 (isotonic star-cone formula)."""
    v0 = V[:, 0]
    W = V[:, 1:]
    lo = v0.copy()
    hi = np.maximum(v0, W.max(axis=1))
    for _ in range(60):
        u = 0.5 * (lo + hi)
        d = (u - v0) - np.maximum(W - u[:, None], 0.0).sum(axis=1)
        pos = d > 0
        hi = np.where(pos, u, hi)
        lo = np.where(pos, lo, u)
    u = 0.5 * (lo + hi)
    return np.asarray((u - v0) ** 2 + (np.maximum(W - u[:, None], 0.0) ** 2).sum(axis=1))


def _draws(T: int, rho: float, N: int, seed: int) -> tuple[Array, Array]:
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((N, T))
    xi = rng.standard_normal((N, T))
    Xi = -(rho + xi[:, [0]] - xi)
    Xi[:, 0] = 0.0
    return g, Xi


def alpha_c(rho: float, T: int, N: int = 400_000, seed: int = 0) -> tuple[float, float]:
    """F3 feasibility threshold 1 / min_tau E dist^2(g - B_tau, C_T), and the tau minimiser."""
    g, Xi = _draws(T, rho, N, seed)

    def f(tau: float) -> float:
        w = g.copy()
        w[:, 1:] += tau * Xi[:, 1:]
        return float(dist2_star(w).mean())

    res = minimize_scalar(f, bounds=(0.0, 8.0), method="bounded", options={"xatol": 1e-4})
    return 1.0 / float(res.fun), float(res.x)


def alpha_c_t2(rho: float) -> float:
    """Closed form of alpha_c(rho, 2)."""
    nd = NormalDist()

    def f(tau: float) -> float:
        a = tau * rho
        b = float(np.sqrt(2.0 * (1.0 + tau * tau)))
        return 0.5 * ((a * a + b * b) * nd.cdf(-a / b) - a * b * nd.pdf(a / b))

    res = minimize_scalar(f, bounds=(0.0, 20.0), method="bounded", options={"xatol": 1e-9})
    return 1.0 / float(res.fun)


@dataclass(frozen=True)
class Prediction:
    """Scalar-program output: p_key coefficient c, noise radius r, norm, key cosine."""

    c: float
    r: float
    norm: float
    cos: float


def hard_program(alpha: float, rho: float, T: int, N: int = 400_000, seed: int = 1) -> Prediction:
    """Min c^2 + r^2 s.t. sqrt(alpha E dist^2(r g + c Xi - e_1, C_T)) <= r."""
    g, Xi = _draws(T, rho, N, seed)
    e1 = np.zeros(T)
    e1[0] = 1.0

    def ed(c: float, r: float) -> float:
        return float(dist2_star(r * g + c * Xi - e1).mean())

    cons = {"type": "ineq", "fun": lambda z: z[1] - np.sqrt(alpha * ed(z[0], z[1]))}
    best = None
    for c0 in (0.5, 1.0):
        res = minimize(lambda z: z[0] ** 2 + z[1] ** 2, [c0, 1.0], constraints=[cons],
                       bounds=[(-10, 10), (1e-3, 10)], method="SLSQP")
        if res.success and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise RuntimeError("hard program did not converge")
    c, r = float(best.x[0]), float(best.x[1])
    nrm = float(np.hypot(c, r))
    return Prediction(c, r, nrm, c / nrm)


def selection_pred(rho: float, cos: float, T: int, N: int = 800_000, seed: int = 2) -> float:
    """P(Z_1 + rho cos > max_{t>=2} Z_t)."""
    Z = np.random.default_rng(seed).standard_normal((N, T))
    return float((Z[:, 0] + rho * cos > Z[:, 1:].max(axis=1)).mean())


def accuracy_pred(rho: float, norm: float, cos: float, T: int, beta: float,
                  N: int = 800_000, seed: int = 3) -> float:
    """Corollary 3.3: E Phi(a_v s_1 / ||s||), s = softmax(beta u), u_t = norm (Z_t + rho cos 1_{t=1}).

    beta = inf is hard selection of the argmax token.
    """
    Z = np.random.default_rng(seed).standard_normal((N, T))
    u = norm * Z
    u[:, 0] += norm * rho * cos
    if np.isinf(beta):
        s = np.zeros_like(u)
        s[np.arange(N), u.argmax(axis=1)] = 1.0
    else:
        e = np.exp(beta * (u - u.max(axis=1, keepdims=True)))
        s = e / e.sum(axis=1, keepdims=True)
    return float(_PHI(rho * s[:, 0] / np.sqrt((s**2).sum(axis=1))).mean())


def _project_capped_simplex(L: Array, cap: float) -> Array:
    """Row-wise projection onto {l >= 0, sum l <= cap}."""
    P = np.maximum(L, 0.0)
    over = P.sum(axis=1) > cap
    if over.any():
        Y = L[over]
        S = -np.sort(-Y, axis=1)
        css = np.cumsum(S, axis=1) - cap
        k = np.arange(1, Y.shape[1] + 1)
        cond = S - css / k > 0
        rho_idx = cond.sum(axis=1) - 1
        theta = css[np.arange(len(Y)), rho_idx] / (rho_idx + 1)
        P[over] = np.maximum(Y - theta[:, None], 0.0)
    return P


def _inner(b: Array, r_over_beta: float, cap: float, iters: int = 80) -> tuple[Array, Array]:
    """max_l l.b - (r/(2 beta)) l^T (I + 11^T) l over the capped simplex; returns (value, ||z||^2)."""
    n, m = b.shape
    if r_over_beta <= 1e-12:
        l = np.zeros_like(b)
        j = b.argmax(axis=1)
        pos = b[np.arange(n), j] > 0
        l[np.arange(n)[pos], j[pos]] = cap
    else:
        Lip = r_over_beta * (m + 1)
        l = np.zeros_like(b)
        y = l.copy()
        t = 1.0
        for _ in range(iters):
            grad = b - r_over_beta * (y + y.sum(axis=1, keepdims=True))
            ln = _project_capped_simplex(y + grad / Lip, cap)
            tn = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
            y = ln + ((t - 1) / tn) * (ln - l)
            l, t = ln, tn
    quad = (l**2).sum(axis=1) + l.sum(axis=1) ** 2
    val = (l * b).sum(axis=1) - 0.5 * r_over_beta * quad
    return val, quad


def soft_program(alpha: float, rho: float, T: int, ctil: float, N: int = 4000, seed: int = 1) -> Prediction:
    """Theorem 4 scalar program at c_v = 0, minimised over (c_k, r) with sup over beta by fixed point."""
    g, Xi = _draws(T, rho, N, seed)
    e1 = np.zeros(T)
    e1[0] = 1.0
    B = np.zeros((T, T - 1))
    B[0, :] = -1.0
    B[1:, :] = np.eye(T - 1)

    def psi(c: float, r: float) -> float:
        base = 0.5 * (c * c + r * r)
        u = r * g + c * Xi - e1
        b = u @ B
        if r < 1e-9:
            val, _ = _inner(b, 0.0, ctil)
            return base + alpha * float(val.mean())
        def q(beta: float) -> float:
            val, _ = _inner(b, r / beta, ctil)
            return -0.5 * r * beta + alpha * float(val.mean())

        grid = np.geomspace(0.01, 400.0, 14)
        qs = [q(x) for x in grid]
        k = int(np.argmax(qs))
        lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
        ref = minimize_scalar(lambda x: -q(x), bounds=(lo, hi), method="bounded",
                              options={"xatol": 1e-3 * lo})
        best = max(0.0, max(qs), -float(ref.fun))
        return base + best

    res = minimize(lambda z: psi(z[0], max(z[1], 0.0)), [0.3, 0.3], method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 400})
    c, r = float(res.x[0]), float(max(res.x[1], 0.0))
    nrm = float(np.hypot(c, r))
    if nrm < 1e-3:
        return Prediction(0.0, 0.0, 0.0, 0.0)
    return Prediction(c, r, nrm, c / nrm)

"""Population accuracy and log loss of softmax pooling as a function of attention scale.

For a fixed attention vector p independent of the test sequence and Gaussian tokens, the
pooled score depends on p only through (||p||, p_key, p_val); see docs/THEORY_NOTES.md,
Corollary 3.3. The functions here evaluate those populations by Monte Carlo with common
random numbers across the scale grid.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from attnmargin.data import Array

_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(40)
_GH_W = _GH_W / _GH_W.sum()


def _softmax_rows(u: Array) -> Array:
    u = u - u.max(axis=1, keepdims=True)
    e = np.exp(u)
    return np.asarray(e / e.sum(axis=1, keepdims=True), dtype=np.float64)


def limit_curves(bs: Array, kappa: float, T: int, a_v: float, n_mc: int = 200_000,
                 seed: int = 0) -> tuple[Array, Array]:
    """Accuracy and log loss at logit scale b, with u_t = b (Z_t + kappa 1{t=1}) (Corollary 3.3)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_mc, T))
    z[:, 0] += kappa
    acc = np.zeros(len(bs))
    loss = np.zeros(len(bs))
    for i, b in enumerate(bs):
        s = _softmax_rows(b * z)
        nrm = np.linalg.norm(s, axis=1)
        mean = a_v * s[:, 0]
        acc[i] = float(ndtr(mean / nrm).mean())
        arg = mean[:, None] + nrm[:, None] * _GH_X[None, :]
        loss[i] = float((np.logaddexp(0.0, -arg) @ _GH_W).mean())
    return acc, loss


def exact_curves(betas: Array, p_norm: float, p_key: float, p_val: float, a_v: float,
                 a_k: float, T: int, n_mc: int = 200_000, seed: int = 0) -> tuple[Array, Array]:
    """Accuracy and log loss of sign(sum_t s_t x_t[0]) with s = softmax(beta X p) at each beta.

    Exact for iid N(0, I_d) tokens and fixed p: the logit of token t is
    p_val x_t[0] + p_key x_t[1] + sqrt(||p||^2 - p_val^2 - p_key^2) w_t.
    """
    rest = max(p_norm**2 - p_val**2 - p_key**2, 0.0)
    rng = np.random.default_rng(seed)
    x0 = rng.standard_normal((n_mc, T))
    x1 = rng.standard_normal((n_mc, T))
    w = rng.standard_normal((n_mc, T))
    y = 2.0 * rng.integers(0, 2, size=n_mc) - 1.0
    x0[:, 0] += a_v * y
    x1[:, 0] += a_k
    u = p_val * x0 + p_key * x1 + np.sqrt(rest) * w
    acc = np.zeros(len(betas))
    loss = np.zeros(len(betas))
    for i, beta in enumerate(betas):
        s = _softmax_rows(beta * u)
        f = (s * x0).sum(axis=1)
        acc[i] = float((y * f > 0).mean())
        loss[i] = float(np.logaddexp(0.0, -y * f).mean())
    return acc, loss


def optimal_scale(kappa: float, T: int, a_v: float, criterion: str = "acc",
                  b_max: float = 12.0, n_grid: int = 241, n_mc: int = 200_000,
                  seed: int = 0) -> tuple[float, float]:
    """Grid argmax (acc) or argmin (loss) of the limit curve; returns (b*, value at b*)."""
    bs = np.linspace(0.0, b_max, n_grid)
    acc, loss = limit_curves(bs, kappa, T, a_v, n_mc, seed)
    if criterion == "acc":
        i = int(np.argmax(acc))
        return float(bs[i]), float(acc[i])
    i = int(np.argmin(loss))
    return float(bs[i]), float(loss[i])

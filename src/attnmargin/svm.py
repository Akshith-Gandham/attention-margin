"""Att-SVM solver (W-parameterisation, Frobenius norm, fixed query z)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cvxpy as _cp
import numpy as np
from scipy.optimize import linprog

from attnmargin.data import Array, IntArray

cp: Any = _cp
FEAS_TOL = 1e-6


@dataclass(frozen=True)
class SvmResult:
    """Outcome of one Att-SVM solve. p is W z; norm_p is its Euclidean norm."""

    feasible: bool
    status: str
    p: Array | None
    norm_p: float | None
    min_constraint: float | None


def constraint_matrix(X: Array, opt: IntArray) -> Array:
    """Rows (x_{i,opt_i} - x_it) for t != opt_i, shape (n (T-1), d)."""
    n, T, d = X.shape
    rows = np.arange(n)
    diff = X[rows, opt, :][:, None, :] - X
    mask = np.ones((n, T), dtype=bool)
    mask[rows, opt] = False
    return np.asarray(diff[mask], dtype=np.float64).reshape(n * (T - 1), d)


def is_feasible(D: Array) -> bool:
    """LP phase-1: exists p with D p >= 1 (equivalent to strict separability)."""
    m, d = D.shape
    res = linprog(
        c=np.zeros(d),
        A_ub=-D,
        b_ub=-np.ones(m),
        bounds=[(None, None)] * d,
        method="highs",
    )
    return bool(res.status == 0)


def solve_att_svm(X: Array, z: Array, opt: IntArray, solver: str = "CLARABEL") -> SvmResult:
    """min ||p|| / ||z|| s.t. (x_opt - x_t)^T p >= 1, with p = W z.

    The constraints depend on W only through W z, so the Frobenius minimiser is
    W = p z^T / ||z||^2 and ||W||_F = ||p|| / ||z||.
    """
    D = constraint_matrix(X, opt)
    if not is_feasible(D):
        return SvmResult(False, "infeasible", None, None, None)
    p = cp.Variable(D.shape[1])
    prob = cp.Problem(cp.Minimize(cp.sum_squares(p)), [D @ p >= 1])
    prob.solve(solver=solver)
    if prob.status not in ("optimal", "optimal_inaccurate") or p.value is None:
        return SvmResult(False, str(prob.status), None, None, None)
    pv = np.asarray(p.value, dtype=np.float64)
    worst = float(np.min(D @ pv))
    ok = worst >= 1.0 - FEAS_TOL
    status = "optimal" if ok else "numerically_infeasible"
    return SvmResult(ok, status, pv if ok else None, float(np.linalg.norm(pv)) if ok else None, worst)


def w_from_p(p: Array, z: Array) -> Array:
    """Rank-one W with W z = p and minimal Frobenius norm."""
    return np.outer(p, z) / float(z @ z)


def solve_soft_svm(X: Array, opt: IntArray, ctil: float, solver: str = "CLARABEL") -> Array | None:
    """min 0.5 ||p||^2 + (ctil / d) sum_i xi_i s.t. (x_opt - x_t)^T p >= 1 - xi_i, xi >= 0."""
    n, T, d = X.shape
    D = constraint_matrix(X, opt)
    owner = np.repeat(np.arange(n), T - 1)
    p = cp.Variable(d)
    xi = cp.Variable(n, nonneg=True)
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(p) + (ctil / d) * cp.sum(xi)),
                      [D @ p >= 1 - xi[owner]])
    prob.solve(solver=solver)
    if prob.status not in ("optimal", "optimal_inaccurate") or p.value is None:
        return None
    return np.asarray(p.value, dtype=np.float64)

"""Per-run metrics (definitions frozen in HYPOTHESES.md and docs/FORMAL_SETUP.md)."""

from __future__ import annotations

import numpy as np

from attnmargin.data import Array, IntArray, score_argmax
from attnmargin.model import attention_probs
from attnmargin.svm import constraint_matrix


def attention_stats(X: Array, p: Array, q: IntArray, y: Array, v: Array) -> dict[str, float]:
    """Entropy H, top mass M, planted mass P, selection F, score-selection F_score."""
    s = attention_probs(X, p)
    n, T = s.shape
    ent = -(s * np.log(np.clip(s, 1e-300, None))).sum(axis=1) / np.log(T)
    arg = np.argmax(s, axis=1)
    rows = np.arange(n)
    return {
        "H": float(ent.mean()),
        "M": float(s.max(axis=1).mean()),
        "P": float(s[rows, q].mean()),
        "F": float((arg == q).mean()),
        "F_score": float((arg == score_argmax(X, y, v)).mean()),
    }


def cosine(a: Array, b: Array) -> float:
    """Cosine between two vectors; for W = w z^T and W' = w' z^T it equals the Frobenius cosine."""
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float(a @ b / (na * nb))


def margin_ratio(X: Array, opt: IntArray, p: Array, norm_p_svm: float) -> float:
    """gamma(W) * ||W_mm||_F with gamma = min margin / ||p||; equals 1 at the SVM optimum."""
    D = constraint_matrix(X, opt)
    npn = float(np.linalg.norm(p))
    if npn == 0.0:
        return float("nan")
    return float(np.min(D @ p) / npn * norm_p_svm)


def selection_rate(X: Array, p: Array, q: IntArray) -> float:
    """Fraction of sequences whose top-logit token is the planted one."""
    return float((np.argmax(X @ p, axis=1) == q).mean())


def readout_accuracy(X: Array, y: Array, v: Array, p: Array, beta: float) -> float:
    """Accuracy of sign(sum_t s_t v^T x_t) with s = softmax(beta X p); beta = inf takes the argmax token."""
    vals = X @ v
    if np.isinf(beta):
        f = vals[np.arange(len(X)), np.argmax(X @ p, axis=1)]
    else:
        f = (attention_probs(X, beta * p) * vals).sum(axis=1)
    return float((np.sign(f) == y).mean())

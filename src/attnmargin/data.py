"""Planted-token data model (see docs/FORMAL_SETUP.md)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

VALUE_AXIS = 0
KEY_AXIS = 1


@dataclass(frozen=True)
class PlantedSpec:
    """n sequences of T tokens in R^d; one planted token per sequence."""

    n: int
    T: int
    d: int
    a_value: float
    a_key: float
    sigma: float = 1.0

    @classmethod
    def with_rho(cls, n: int, T: int, d: int, rho: float) -> PlantedSpec:
        """Value and key amplitudes both equal rho (sigma = 1)."""
        return cls(n=n, T=T, d=d, a_value=rho, a_key=rho)


@dataclass(frozen=True)
class Planted:
    """Tokens X (n, T, d), labels y in {-1, +1}, planted positions q."""

    X: Array
    y: Array
    q: IntArray


def head_and_query(d: int) -> tuple[Array, Array]:
    """Fixed head v = e_0 and query z = e_1."""
    if d < 2:
        raise ValueError("d must be at least 2")
    v = np.zeros(d)
    z = np.zeros(d)
    v[VALUE_AXIS] = 1.0
    z[KEY_AXIS] = 1.0
    return v, z


def make_planted(spec: PlantedSpec, seed: int) -> Planted:
    """Draw a dataset. The label is encoded only in the planted token's value coordinate."""
    if spec.d < 2 or spec.T < 2 or spec.n < 1:
        raise ValueError("need d >= 2, T >= 2, n >= 1")
    rng = np.random.default_rng(seed)
    X = spec.sigma * rng.standard_normal((spec.n, spec.T, spec.d))
    y = (2 * rng.integers(0, 2, size=spec.n) - 1).astype(np.float64)
    q = rng.integers(0, spec.T, size=spec.n).astype(np.int64)
    rows = np.arange(spec.n)
    X[rows, q, VALUE_AXIS] += spec.a_value * y
    X[rows, q, KEY_AXIS] += spec.a_key
    return Planted(X=X, y=y, q=q)


def score_argmax(X: Array, y: Array, v: Array) -> IntArray:
    """Theory's optimal token: argmax_t y_i v^T x_it."""
    scores = y[:, None] * (X @ v)
    return np.asarray(np.argmax(scores, axis=1), dtype=np.int64)

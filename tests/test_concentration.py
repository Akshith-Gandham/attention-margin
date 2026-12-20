import numpy as np
from scipy.special import ndtr

from attnmargin.concentration import exact_curves, limit_curves, optimal_scale
from attnmargin.data import PlantedSpec, head_and_query, make_planted
from attnmargin.model import attention_probs


def test_zero_scale_is_uniform_pooling() -> None:
    acc, loss = limit_curves(np.array([0.0]), kappa=1.0, T=8, a_v=2.0, n_mc=1000)
    assert abs(acc[0] - ndtr(2.0 / np.sqrt(8))) < 1e-12
    assert 0 < loss[0] < 1


def test_limit_matches_exact_when_value_component_is_zero() -> None:
    a_v, a_k, T = 2.0, 1.5, 8
    p_norm, p_key = 3.0, 1.2
    betas = np.array([0.1, 0.3, 1.0])
    ex, exl = exact_curves(betas, p_norm, p_key, 0.0, a_v, a_k, T, n_mc=200_000, seed=1)
    li, lil = limit_curves(betas * p_norm, a_k * p_key / p_norm, T, a_v, n_mc=200_000, seed=2)
    assert np.abs(ex - li).max() < 0.006
    assert np.abs(exl - lil).max() < 0.006


def test_exact_reduction_matches_direct_evaluation() -> None:
    d, T, rho = 12, 6, 1.5
    rng = np.random.default_rng(5)
    p = rng.standard_normal(d)
    p[0], p[1] = 0.4, 0.9
    te = make_planted(PlantedSpec(200_000, T, d, rho, rho), 3)
    v, _ = head_and_query(d)
    betas = np.array([0.0, 0.5, 2.0])
    direct = []
    for b in betas:
        f = (attention_probs(te.X, b * p) * (te.X @ v)).sum(axis=1)
        direct.append(float((np.sign(f) == te.y).mean()))
    ex, _ = exact_curves(betas, float(np.linalg.norm(p)), p[1], p[0], rho, rho, T, n_mc=200_000, seed=4)
    assert np.abs(np.array(direct) - ex).max() < 0.008


def test_first_order_criterion() -> None:
    b0, _ = optimal_scale(0.0, 8, 1.0, n_mc=100_000)
    b1, _ = optimal_scale(0.5, 8, 1.0, n_mc=100_000)
    assert b0 == 0.0
    assert b1 > 0.0

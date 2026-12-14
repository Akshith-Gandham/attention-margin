import cvxpy as cp
import numpy as np
import pytest

from attnmargin.data import PlantedSpec, make_planted
from attnmargin.svm import constraint_matrix, is_feasible, solve_att_svm, w_from_p


def test_two_token_hand_instance():
    X = np.array([[[1.0, 0.0], [-1.0, 0.0]]])
    z = np.array([1.0, 0.0])
    res = solve_att_svm(X, z, np.array([0]))
    assert res.feasible
    assert np.allclose(res.p, [0.5, 0.0], atol=1e-6)
    assert res.norm_p == pytest.approx(0.5, abs=1e-6)


def test_two_sample_orthogonal_constraints():
    X = np.array([[[1.0, 0.0], [0.0, 0.0]], [[0.0, 1.0], [0.0, 0.0]]])
    z = np.array([1.0, 0.0])
    res = solve_att_svm(X, z, np.array([0, 0]))
    assert np.allclose(res.p, [1.0, 1.0], atol=1e-5)
    assert res.norm_p == pytest.approx(np.sqrt(2), abs=1e-5)


def test_three_token_hand_instance():
    X = np.array([[[1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]])
    z = np.array([1.0, 0.0])
    D = constraint_matrix(X, np.array([0]))
    assert np.allclose(D, [[1.0, -1.0], [1.0, 1.0]])
    res = solve_att_svm(X, z, np.array([0]))
    assert np.allclose(res.p, [1.0, 0.0], atol=1e-5)
    assert res.norm_p == pytest.approx(1.0, abs=1e-5)


def test_infeasible_instance():
    X = np.array([[[1.0, 0.0], [-1.0, 0.0]], [[-1.0, 0.0], [1.0, 0.0]]])
    z = np.array([1.0, 0.0])
    res = solve_att_svm(X, z, np.array([0, 0]))
    assert not res.feasible and res.p is None
    assert res.status == "infeasible"


def test_w_space_solve_matches_p_reduction():
    rng = np.random.default_rng(0)
    d, n, T = 6, 3, 3
    X = rng.standard_normal((n, T, d))
    z = rng.standard_normal(d) * 2.0
    opt = np.array([0, 1, 2])
    res = solve_att_svm(X, z, opt)
    assert res.feasible
    W = cp.Variable((d, d))
    D = constraint_matrix(X, opt)
    rows = []
    for i in range(n):
        for t in range(T):
            if t != opt[i]:
                rows.append((X[i, opt[i]] - X[i, t]) @ W @ z >= 1)
    prob = cp.Problem(cp.Minimize(cp.norm(W, "fro")), rows)
    prob.solve(solver="CLARABEL")
    assert prob.value == pytest.approx(res.norm_p / np.linalg.norm(z), rel=1e-4)
    W_p = w_from_p(res.p, z)
    assert np.allclose(W.value, W_p, atol=1e-4)
    assert D.shape == (n * (T - 1), d)


def test_cover_threshold_two_tokens_no_signal():
    d, trials = 60, 20
    spec_lo = PlantedSpec(n=int(1.5 * d), T=2, d=d, a_value=0.0, a_key=0.0)
    spec_hi = PlantedSpec(n=int(2.6 * d), T=2, d=d, a_value=0.0, a_key=0.0)
    feas = {}
    for name, spec in (("lo", spec_lo), ("hi", spec_hi)):
        hits = 0
        for seed in range(trials):
            data = make_planted(spec, seed)
            hits += is_feasible(constraint_matrix(data.X, data.q))
        feas[name] = hits / trials
    assert feas["lo"] >= 0.95
    assert feas["hi"] <= 0.05


def test_feasible_generic_when_d_large():
    spec = PlantedSpec(n=8, T=6, d=16, a_value=0.0, a_key=0.0)
    for seed in range(5):
        data = make_planted(spec, seed)
        assert is_feasible(constraint_matrix(data.X, data.q))

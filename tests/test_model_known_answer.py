import numpy as np
import pytest

from attnmargin.data import PlantedSpec, head_and_query, make_planted, score_argmax
from attnmargin.metrics import attention_stats, cosine
from attnmargin.model import TrainConfig, attention_probs, train_gd, train_gd_full_w
from attnmargin.svm import solve_att_svm


def test_planted_generator_shapes_and_seed():
    spec = PlantedSpec.with_rho(10, 5, 8, 3.0)
    a, b = make_planted(spec, 3), make_planted(spec, 3)
    assert a.X.shape == (10, 5, 8)
    assert np.array_equal(a.X, b.X) and np.array_equal(a.q, b.q)
    assert set(np.unique(a.y)) <= {-1.0, 1.0}


def test_score_argmax_equals_planted_at_high_snr():
    spec = PlantedSpec.with_rho(200, 8, 16, 12.0)
    data = make_planted(spec, 0)
    v, _ = head_and_query(16)
    assert (score_argmax(data.X, data.y, v) == data.q).mean() > 0.99


def test_lemma1_full_w_matches_p_form():
    spec = PlantedSpec.with_rho(6, 4, 5, 2.0)
    data = make_planted(spec, 1)
    v, _ = head_and_query(5)
    z = np.zeros(5)
    z[1] = 2.0
    steps, lr = 40, 0.5
    W = train_gd_full_w(data.X, data.y, v, z, steps, lr)
    # Lemma 1: W(t) z equals the p-form iterate when W uses step lr/|z|^2
    res = train_gd(data.X, data.y, v, TrainConfig(steps=steps, lr=lr))
    assert np.allclose(W @ z, res.p, atol=1e-8)
    assert np.linalg.matrix_rank(W, tol=1e-12) == 1


def test_attention_probs_rows_sum_to_one():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((4, 5, 3))
    p = rng.standard_normal(3) * 50
    s = attention_probs(X, p)
    assert np.allclose(s.sum(axis=1), 1.0)


@pytest.mark.slow
def test_separable_regime_selects_planted_token():
    spec = PlantedSpec.with_rho(n=32, T=16, d=64, rho=6.0)
    data = make_planted(spec, 0)
    v, z = head_and_query(64)
    res = train_gd(data.X, data.y, v, TrainConfig(steps=20000, lr=1.0, snapshots=(1, 20000)))
    stats = attention_stats(data.X, res.p, data.q, data.y, v)
    assert res.losses[20000] < res.losses[1]
    assert stats["F"] >= 0.95
    svm = solve_att_svm(data.X, z, data.q)
    assert svm.feasible and svm.p is not None
    assert cosine(res.p, svm.p) > 0.5

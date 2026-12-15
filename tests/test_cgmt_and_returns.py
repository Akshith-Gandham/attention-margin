import numpy as np
import pandas as pd
import pytest

from attnmargin import cgmt
from attnmargin.data import PlantedSpec, head_and_query, make_planted
from attnmargin.metrics import readout_accuracy, selection_rate
from attnmargin.returns import token_features, windows
from attnmargin.svm import solve_soft_svm


def test_cgmt_t2_closed_form_matches_mc():
    exact = cgmt.alpha_c_t2(1.0)
    mc, _ = cgmt.alpha_c(1.0, 2, N=200_000, seed=0)
    assert mc == pytest.approx(exact, rel=0.015)


def test_soft_program_collapse_returns_zero_cosine():
    pr = cgmt.soft_program(alpha=2.0, rho=0.5, T=8, ctil=2.0, N=200, seed=1)
    assert pr.norm == 0.0
    assert pr.cos == 0.0


def test_soft_svm_collapse_at_low_rho():
    data = make_planted(PlantedSpec.with_rho(400, 8, 200, 0.5), seed=3000)
    p = solve_soft_svm(data.X, data.q, ctil=2.0)
    assert p is not None
    assert float(np.linalg.norm(p)) < 1e-6


def test_selection_rate_and_readout_accuracy():
    spec = PlantedSpec.with_rho(200, 4, 16, 5.0)
    data = make_planted(spec, 0)
    v, z = head_and_query(16)
    assert selection_rate(data.X, z, data.q) > 0.99
    assert readout_accuracy(data.X, data.y, v, z, float("inf")) > 0.99
    assert readout_accuracy(data.X, data.y, v, z, 1.0) > 0.95


def test_returns_pipeline_has_no_lookahead():
    n_days = 110
    dates = pd.date_range("2020-01-01", periods=n_days, freq="B")
    rng = np.random.default_rng(7)
    close = 100.0 * np.exp(np.cumsum(0.01 * rng.standard_normal(n_days)))
    df = pd.DataFrame(
        {
            "Close": close,
            "Open": close * (1.0 + 0.002 * rng.standard_normal(n_days)),
            "High": close * 1.02,
            "Low": close * 0.98,
            "Volume": 1_000_000.0 * np.exp(0.2 * rng.standard_normal(n_days)),
        },
        index=dates,
    )
    X, y, label_dates = windows(df, T=20)
    feats = token_features(df)
    assert X.shape[1:] == (20, 5)
    # Perturb the final close price: no prior window ending before n_days-1 may change its features.
    df_perturbed = df.copy()
    df_perturbed.iloc[-1, df_perturbed.columns.get_loc("Close")] *= 2.0
    df_perturbed.iloc[-1, df_perturbed.columns.get_loc("Volume")] *= 10.0
    feats_p = token_features(df_perturbed)
    assert np.allclose(feats[:-1], feats_p[:-1], equal_nan=True)
    # Earlier windows except the last labeled window retain identical X and y.
    X2, y2, ld2 = windows(df_perturbed, T=20)
    keep = label_dates < dates[-1]
    assert np.allclose(X[keep], X2[ld2 < dates[-1]])
    assert np.allclose(y[keep], y2[ld2 < dates[-1]])

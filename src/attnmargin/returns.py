"""Windowed OHLCV tokens for the Stage 2B study (see HYPOTHESES.md AMENDMENT 12)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

Array = npt.NDArray[np.float64]
N_FEATURES = 5


def token_features(df: pd.DataFrame) -> Array:
    """Per-day features: return, log range, close/open, overnight gap, trailing log-volume z-score."""
    c, o, h, lo, v = (df[k].to_numpy(dtype=float) for k in ("Close", "Open", "High", "Low", "Volume"))
    r = np.r_[np.nan, np.diff(np.log(c))]
    gap = np.r_[np.nan, np.log(o[1:] / c[:-1])]
    lv = pd.Series(np.log(np.maximum(v, 1.0)))
    z = ((lv - lv.rolling(60).mean()) / lv.rolling(60).std()).to_numpy()
    return np.column_stack([r, np.log(h / lo), np.log(c / o), gap, z])


def windows(df: pd.DataFrame, T: int) -> tuple[Array, Array, pd.DatetimeIndex]:
    """Windows ending at t (tokens t-T+1..t), labels sign(log C_{t+1}/C_t), label dates."""
    f = token_features(df)
    c = df["Close"].to_numpy(dtype=float)
    nxt = np.r_[np.diff(np.log(c)), np.nan]
    dates = pd.DatetimeIndex(df.index)
    start = 60 + T
    idx = np.arange(start, len(df) - 1)
    X = np.stack([f[i - T + 1: i + 1] for i in idx])
    y = np.sign(nxt[idx])
    keep = (y != 0) & np.isfinite(X).all(axis=(1, 2))
    return X[keep], y[keep], dates[idx + 1][keep]


def load_split(tickers: list[str], data_dir: Path, T: int) -> tuple[Array, Array, pd.DatetimeIndex]:
    """Stack windows over tickers."""
    xs, ys, ds = [], [], []
    for t in tickers:
        df = pd.read_csv(data_dir / f"{t}.csv", index_col=0, parse_dates=True)
        x, y, d = windows(df, T)
        xs.append(x)
        ys.append(y)
        ds.append(d)
    return np.concatenate(xs), np.concatenate(ys), pd.DatetimeIndex(np.concatenate([d.values for d in ds]))

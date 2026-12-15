import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm as _norm

from attnmargin.manifest import build_manifest, write_result
from attnmargin.returns import load_split
from attnmargin.svm import constraint_matrix, is_feasible

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/prices")
ap.add_argument("--manifest", default="data/MANIFEST.json")
ap.add_argument("--T", type=int, default=20)
ap.add_argument("--batches", type=int, default=4000)
ap.add_argument("--nbs", type=int, nargs="+", default=[1, 2, 3, 4, 6])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
args = ap.parse_args()
T = args.T
D = 5
man = json.load(open(args.manifest))
TEST = man["test"]
data_sha = hashlib.sha256(open(args.manifest, "rb").read()).hexdigest()


def sub(tickers, lo, hi):
    X, y, d = load_split(tickers, Path(args.data), T)
    m = (d >= pd.Timestamp(lo)) & (d <= pd.Timestamp(hi))
    return X[m], y[m]


Xtr, _ = sub(TEST, "2010-01-01", "2018-12-31")
Xte, yte = sub(TEST, "2019-01-01", "2024-12-30")
mu = Xtr.reshape(-1, D).mean(0)
sd = Xtr.reshape(-1, D).std(0)
Xte = (Xte - mu) / sd
rng = np.random.default_rng(args.seed)
flat = Xte.reshape(-1, D)
COV = np.cov(flat.T)
RANKS = [np.sort(flat[:, j]) for j in range(D)]


def gaussianise(X):
    out = np.empty_like(X)
    for j in range(D):
        r = np.searchsorted(RANKS[j], X[..., j], side="left") + 0.5
        out[..., j] = _norm.ppf(r / (len(RANKS[j]) + 1))
    return out


def shuffle_unsigned(X):
    Y = X.copy()
    for i in range(len(Y)):
        perm = rng.permutation(T)
        Y[i][:, [1, 4]] = X[i][perm][:, [1, 4]]
    return Y


COND = {
    "a_full": (list(range(5)), lambda X: X),
    "b1_return_only": ([0], lambda X: X),
    "b2_signed3": ([0, 2, 3], lambda X: X),
    "c1_rank_gauss": (list(range(5)), gaussianise),
    "c2_shuffle_unsigned": (list(range(5)), shuffle_unsigned),
}


def feas(X, y, cols):
    Xc = X[..., cols]
    opt = np.argmax(y[:, None] * Xc[..., 0], axis=1)
    return is_feasible(constraint_matrix(Xc, opt))


def wilson(c, B, z=2.576):
    ph = c / B
    den = 1 + z * z / B
    ce = (ph + z * z / (2 * B)) / den
    hw = z * math.sqrt(ph * (1 - ph) / B + z * z / (4 * B * B)) / den
    return {"frac": ph, "wilson99_low": ce - hw, "wilson99_high": ce + hw}


def diff(c1, c2, B, z=2.576):
    p1, p2 = c1 / B, c2 / B
    se = math.sqrt(p1 * (1 - p1) / B + p2 * (1 - p2) / B)
    return {"diff": p1 - p2, "ci99_low": p1 - p2 - z * se, "ci99_high": p1 - p2 + z * se}


if __name__ == "__main__":
    t0 = time.time()
    B = args.batches
    out = {"n_test_windows": int(len(yte))}
    for nb in args.nbs:
        cnt = {k: 0 for k in COND}
        cnt["d_matched_cov_gauss"] = 0
        null = {1: 0, 3: 0, 5: 0}
        for _ in range(B):
            ii = rng.choice(len(yte), nb, replace=False)
            Xb, yb = Xte[ii], yte[ii]
            for k, (cols, fn) in COND.items():
                cnt[k] += feas(fn(Xb), yb, cols)
            Xg = rng.multivariate_normal(np.zeros(D), COV, size=(nb, T))
            yg = rng.choice([-1.0, 1.0], nb)
            cnt["d_matched_cov_gauss"] += feas(Xg, yg, list(range(5)))
            for dim in null:
                Xn = rng.standard_normal((nb, T, dim))
                yn = rng.choice([-1.0, 1.0], nb)
                null[dim] += feas(Xn, yn, list(range(dim)))
        cell = {"nulls": {f"iid_d{dim}": wilson(c, B) for dim, c in null.items()}, "conditions": {}}
        ref = {"a_full": 5, "b1_return_only": 1, "b2_signed3": 3, "c1_rank_gauss": 5,
               "c2_shuffle_unsigned": 5, "d_matched_cov_gauss": 5}
        for k, c in cnt.items():
            e = wilson(c, B)
            e["excess_vs_iid_same_d"] = diff(c, null[ref[k]], B)
            cell["conditions"][k] = e
        out[f"nb{nb}"] = cell
        print("n_b", nb, {k: round(v["frac"], 3) for k, v in cell["conditions"].items()},
              {k: round(v["frac"], 3) for k, v in cell["nulls"].items()}, round(time.time() - t0), "s", flush=True)
    cfg = {k: v for k, v in vars(args).items() if k != "out"}
    write_result(args.out, build_manifest(cfg, [args.seed], time.time() - t0, data_sha256=data_sha), out)
    print("done", round(time.time() - t0, 1), "s")
